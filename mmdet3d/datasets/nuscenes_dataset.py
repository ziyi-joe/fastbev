# Copyright (c) OpenMMLab. All rights reserved.
import mmcv
import numpy as np
import torch
import pyquaternion
import tempfile
import copy
from nuscenes.utils.data_classes import Box as NuScenesBox
from os import path as osp
from pyquaternion import Quaternion

from mmdet.datasets import DATASETS
from ..core import show_result


class _LmdbInfoList:
    """Lazy-loading list backed by an LMDB store of pickled info dicts.

    The LMDB env is opened on first access so the object is fork-safe:
    worker processes each open their own file descriptor after fork.
    """

    def __init__(self, lmdb_path, indices=None):
        self._path = lmdb_path
        self._env = None
        self._indices = indices  # list[int] or None (None = full range)

    def _open(self):
        import lmdb
        if self._env is None:
            self._env = lmdb.open(
                self._path, readonly=True, lock=False,
                readahead=False, meminit=False)

    def __len__(self):
        if self._indices is not None:
            return len(self._indices)
        self._open()
        with self._env.begin() as txn:
            return int(txn.get(b'__len__').decode())

    def __getitem__(self, idx):
        import pickle
        if isinstance(idx, slice):
            total = len(self)
            indices = list(range(total))[idx]
            real_indices = (
                [self._indices[i] for i in indices]
                if self._indices is not None else indices)
            return _LmdbInfoList(self._path, real_indices)
        if self._indices is not None:
            idx = self._indices[idx]
        self._open()
        with self._env.begin() as txn:
            return pickle.loads(txn.get(str(idx).encode()))

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]
class _ConcatLmdbInfoList:
    """Lazy concatenation of multiple _LmdbInfoList (or list) objects."""

    def __init__(self, wrappers):
        self._wrappers = wrappers
        self._lengths = [len(w) for w in wrappers]
        self._total = sum(self._lengths)
        # cumulative offsets for index lookup
        self._offsets = []
        acc = 0
        for l in self._lengths:
            self._offsets.append(acc)
            acc += l

    def __len__(self):
        return self._total

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            indices = list(range(self._total))[idx]
            return [self[i] for i in indices]
        if idx < 0:
            idx += self._total
        # binary search for which wrapper owns this index
        import bisect
        wi = bisect.bisect_right(self._offsets, idx) - 1
        return self._wrappers[wi][idx - self._offsets[wi]]

    def __iter__(self):
        for w in self._wrappers:
            yield from w


from ..core.bbox import Box3DMode, Coord3DMode, LiDARInstance3DBoxes
from .custom_3d import Custom3DDataset
from .pipelines import Compose

import ipdb


@DATASETS.register_module()
class NuScenesDataset(Custom3DDataset):
    r"""NuScenes Dataset.

    This class serves as the API for experiments on the NuScenes Dataset.

    Please refer to `NuScenes Dataset <https://www.nuscenes.org/download>`_
    for data downloading.

    Args:
        ann_file (str): Path of annotation file.
        pipeline (list[dict], optional): Pipeline used for data processing.
            Defaults to None.
        data_root (str): Path of dataset root.
        classes (tuple[str], optional): Classes used in the dataset.
            Defaults to None.
        load_interval (int, optional): Interval of loading the dataset. It is
            used to uniformly sample the dataset. Defaults to 1.
        with_velocity (bool, optional): Whether include velocity prediction
            into the experiments. Defaults to True.
        modality (dict, optional): Modality to specify the sensor data used
            as input. Defaults to None.
        box_type_3d (str, optional): Type of 3D box of this dataset.
            Based on the `box_type_3d`, the dataset will encapsulate the box
            to its original format then converted them to `box_type_3d`.
            Defaults to 'LiDAR' in this dataset. Available options includes.
            - 'LiDAR': Box in LiDAR coordinates.
            - 'Depth': Box in depth coordinates, usually for indoor dataset.
            - 'Camera': Box in camera coordinates.
        filter_empty_gt (bool, optional): Whether to filter empty GT.
            Defaults to True.
        test_mode (bool, optional): Whether the dataset is in test mode.
            Defaults to False.
        eval_version (bool, optional): Configuration version of evaluation.
            Defaults to  'detection_cvpr_2019'.
        use_valid_flag (bool): Whether to use `use_valid_flag` key in the info
            file as mask to filter gt_boxes and gt_names. Defaults to False.
    """
    NameMapping = {
        'movable_object.barrier': 'barrier',
        'vehicle.bicycle': 'bicycle',
        'vehicle.bus.bendy': 'bus',
        'vehicle.bus.rigid': 'bus',
        'vehicle.car': 'car',
        'vehicle.construction': 'construction_vehicle',
        'vehicle.motorcycle': 'motorcycle',
        'human.pedestrian.adult': 'pedestrian',
        'human.pedestrian.child': 'pedestrian',
        'human.pedestrian.construction_worker': 'pedestrian',
        'human.pedestrian.police_officer': 'pedestrian',
        'movable_object.trafficcone': 'traffic_cone',
        'vehicle.trailer': 'trailer',
        'vehicle.truck': 'truck'
    }
    DefaultAttribute = {
        'car': 'vehicle.parked',
        'pedestrian': 'pedestrian.moving',
        'trailer': 'vehicle.parked',
        'truck': 'vehicle.parked',
        'bus': 'vehicle.moving',
        'motorcycle': 'cycle.without_rider',
        'construction_vehicle': 'vehicle.parked',
        'bicycle': 'cycle.without_rider',
        'barrier': '',
        'traffic_cone': '',
    }
    AttrMapping = {
        'cycle.with_rider': 0,
        'cycle.without_rider': 1,
        'pedestrian.moving': 2,
        'pedestrian.standing': 3,
        'pedestrian.sitting_lying_down': 4,
        'vehicle.moving': 5,
        'vehicle.parked': 6,
        'vehicle.stopped': 7,
    }
    AttrMapping_rev = [
        'cycle.with_rider',
        'cycle.without_rider',
        'pedestrian.moving',
        'pedestrian.standing',
        'pedestrian.sitting_lying_down',
        'vehicle.moving',
        'vehicle.parked',
        'vehicle.stopped',
    ]
    # https://github.com/nutonomy/nuscenes-devkit/blob/57889ff20678577025326cfc24e57424a829be0a/python-sdk/nuscenes/eval/detection/evaluate.py#L222 # noqa
    ErrNameMapping = {
        'trans_err': 'mATE',
        'scale_err': 'mASE',
        'orient_err': 'mAOE',
        'vel_err': 'mAVE',
        'attr_err': 'mAAE'
    }
    CLASSES = ('car', 'truck', 'trailer', 'bus', 'construction_vehicle',
               'bicycle', 'motorcycle', 'pedestrian', 'traffic_cone',
               'barrier')

    def __init__(self,
                 ann_file,
                 pipeline=None,
                 data_root=None,
                 classes=None,
                 load_interval=1,
                 with_velocity=True,
                 modality=None,
                 box_type_3d='LiDAR',
                 filter_empty_gt=True,
                 test_mode=False,
                 eval_version='detection_cvpr_2019',
                 use_valid_flag=False,
                 sequential=False,
                 n_times=2,
                 speed_mode='relative_dis',
                 prev_only=False,
                 next_only=False,
                 train_adj_ids=None,
                 test_adj='prev',
                 test_adj_ids=None,
                 test_time_id=1,
                 max_interval=3,
                 min_interval=0,
                 fix_direction=False,
                 verbose=False,
                 velocity_sidecars=None,
                 mask_invalid_velocity=False,
                 ignore_velocity_versions=None):
        self.load_interval = load_interval
        self.use_valid_flag = use_valid_flag
        self.velocity_sidecars = velocity_sidecars
        self.mask_invalid_velocity = mask_invalid_velocity
        self.ignore_velocity_versions = set(ignore_velocity_versions or [])
        self._vel_sidecar = {}
        self._vel_sidecar_frame = {}
        if velocity_sidecars:
            self._load_velocity_sidecars(velocity_sidecars)
        super().__init__(
            data_root=data_root,
            ann_file=ann_file,
            pipeline=pipeline,
            classes=classes,
            modality=modality,
            box_type_3d=box_type_3d,
            filter_empty_gt=filter_empty_gt,
            test_mode=test_mode)

        self.with_velocity = with_velocity
        self.eval_version = eval_version
        from nuscenes.eval.detection.config import config_factory
        self.eval_detection_configs = config_factory(self.eval_version)
        if self.modality is None:
            self.modality = dict(
                use_camera=False,
                use_lidar=True,
                use_radar=False,
                use_map=False,
                use_external=False,
            )
        self.sequential = sequential
        self.n_times = n_times
        self.prev_only = prev_only
        self.next_only = next_only
        self.train_adj_ids = train_adj_ids
        self.test_adj = test_adj
        self.test_adj_ids = test_adj_ids
        self.test_time_id = test_time_id
        self.max_interval = max_interval
        self.min_interval = min_interval
        self.speed_mode = speed_mode
        self.fix_direction = fix_direction
        self.verbose = verbose
        self.test_mode = test_mode
        self.vis_cam = {
            "nusc": "FRONT",
            "beijing": "FRONT",
            "waymo": "FRONT",
            "qirui": "FRONT",
            "nv": "FRONT"
        }
        self.version = {
            "nusc": 0,
            "beijing": 1,
            "waymo": 2,
            "qirui": 3,
            "nv": 4,
        }

    def _load_velocity_sidecars(self, sidecars):
        import pickle
        if isinstance(sidecars, str):
            sidecars = [sidecars]
        for path in sidecars:
            with open(path, 'rb') as f:
                data = pickle.load(f)
            if isinstance(data, dict) and 'velocities' in data and isinstance(data['velocities'], dict):
                frame = (data.get('metadata') or {}).get('frame', 'ego')
                vels = data['velocities']
            else:
                # Legacy Sparse4D sidecar format: {token: (N, 2)} in lidar frame
                frame = 'lidar'
                vels = data
            for tok, arr in vels.items():
                k = str(tok)
                self._vel_sidecar[k] = arr
                self._vel_sidecar_frame[k] = frame

    def _adj_timestamp(self, item):
        if isinstance(item, int):
            return self.data_infos[item]['timestamp']
        if isinstance(item, dict):
            if 'timestamp' in item:
                return item['timestamp']
            for cam in (item.get('cams') or {}).values():
                if isinstance(cam, dict) and 'timestamp' in cam:
                    return cam['timestamp']
        return 0

    def _sort_adj_nearest_first(self, adj_list, adjacent):
        """Order prev/next so index 0 is the nearest neighbour in time.

        Qirui prev is stored farthest-first; dianchuang is nearest-first.
        Sorting makes train/test_adj_ids=[0, 1, 2] mean t-0.1s / t-0.2s /
        t-0.3s (10 Hz) on both.
        """
        if not adj_list:
            return adj_list
        reverse = (adjacent == 'prev')
        return sorted(adj_list, key=self._adj_timestamp, reverse=reverse)


    def get_cat_ids(self, idx):
        """Get category distribution of single scene.

        Args:
            idx (int): Index of the data_info.

        Returns:
            dict[list]: for each category, if the current scene
                contains such boxes, store a list containing idx,
                otherwise, store empty list.
        """
        info = self.data_infos[idx]
        if self.use_valid_flag:
            mask = info['valid_flag']
            gt_names = set(info['gt_names'][mask])
        else:
            gt_names = set(info['gt_names'])

        cat_ids = []
        for name in gt_names:
            if name in self.CLASSES:
                cat_ids.append(self.cat2id[name])
        return cat_ids

    def _load_lmdb(self, lmdb_path):
        wrapper = _LmdbInfoList(lmdb_path)
        if self.load_interval > 1:
            wrapper = wrapper[::self.load_interval]
        return wrapper

    def load_annotations(self, ann_file):
        """Load annotations from ann_file.

        Args:
            ann_file (str or list[str]): Path(s) of the annotation file(s).
                If a list is given, infos from all files are merged.
                Paths ending with '.lmdb' are loaded lazily via LMDB.

        Returns:
            list[dict]: List of annotations sorted by timestamps.
        """
        if isinstance(ann_file, (list, tuple)):
            wrappers = []
            for f in ann_file:
                if f.endswith('.lmdb'):
                    wrappers.append(self._load_lmdb(f))
                else:
                    data = mmcv.load(f)
                    wrappers.append(data['infos'])
            if not self.test_mode:
                # sort by timestamp requires materialising all infos once
                all_infos = list(_ConcatLmdbInfoList(wrappers))
                all_infos = sorted(all_infos, key=lambda e: e['timestamp'])
                return all_infos[::self.load_interval]
            concat = _ConcatLmdbInfoList(wrappers)
            if self.load_interval > 1:
                indices = list(range(0, len(concat), self.load_interval))
                return [concat[i] for i in indices]
            return concat
        else:
            if ann_file.endswith('.lmdb'):
                return self._load_lmdb(ann_file)
            data = mmcv.load(ann_file)
            data_infos = data['infos']
            if not self.test_mode:
                data_infos = list(
                    sorted(data_infos, key=lambda e: e['timestamp']))
            data_infos = data_infos[::self.load_interval]
        # self.metadata = data['metadata']
        # self.version = self.metadata['version']
        return data_infos

    def get_data_info(self, index):
        """Get data info according to the given index.

        Args:
            index (int): Index of the sample data to get.

        Returns:
            dict: Data information that will be passed to the data \
                preprocessing pipelines. It includes the following keys:

                - sample_idx (str): Sample index.
                - pts_filename (str): Filename of point clouds.
                - sweeps (list[dict]): Infos of sweeps.
                - timestamp (float): Sample timestamp.
                - img_filename (str, optional): Image filename.
                - lidar2img (list[np.ndarray], optional): Transformations \
                    from lidar to different cameras.
                - ann_info (dict): Annotation info.
        """
        info = self.data_infos[index]
        version = info['version']
        vis_cam = self.vis_cam[version]
        vis_info = dict(
            lidar2ego_rotation=info['lidar2ego_rotation'],
            lidar2ego_translation=info['lidar2ego_translation'],
            ego2global_rotation=info['ego2global_rotation'],
            ego2global_translation=info['ego2global_translation'],
            sensor2lidar_rotation=info['cams'][vis_cam]['sensor2lidar_rotation'],
            sensor2lidar_translation=info['cams'][vis_cam]['sensor2lidar_translation'],
            cam_intrinsic=info['cams'][vis_cam]['cam_intrinsic'],
            cam_info=dict(
                ego2global_translation=info['cams'][vis_cam]['ego2global_translation'],
                ego2global_rotation=info['cams'][vis_cam]['ego2global_rotation']
            )
        )
        # standard protocal modified from SECOND.Pytorch
        input_dict = dict(
            sample_idx=info['token'],
            pts_filename=info['lidar_path'],
            # sweeps=info['sweeps'],
            timestamp=info['timestamp'] / 1e6,
            ego_vel=info['velo'],
            vis_info=vis_info,
            lanes=info['lanes'] if 'lanes' in info else None,
            lane_types=info['lane_types'] if 'lanes' in info else None,
        )
        if self.modality['use_camera']:
            image_paths = []
            lidar2img_rts = []
            ego2cam_rts = []
            ego2img_augs = []
            intrinsics = []
            kws = [
                'sensor2ego_translation',
                'sensor2ego_rotation',
                'ego2global_translation',
                'ego2global_rotation',
                'sensor2lidar_rotation',
                'sensor2lidar_translation',
                'cam_intrinsic'
            ]
            for cam_type, cam_info in info['cams'].items():
                image_paths.append(cam_info['data_path'])


                # obtain lidar to image transformation matrix
                intrinsic = cam_info['cam_intrinsic']

                lidar2cam_r = np.linalg.inv(cam_info['sensor2lidar_rotation'])
                lidar2cam_t = cam_info[
                    'sensor2lidar_translation'] @ lidar2cam_r.T
                lidar2cam_rt = np.eye(4)
                lidar2cam_rt[:3, :3] = lidar2cam_r.T
                lidar2cam_rt[3, :3] = -lidar2cam_t

                # keep aug rts
                rot = Quaternion(cam_info['sensor2ego_rotation']).rotation_matrix
                tran = cam_info['sensor2ego_translation']
                ego2img_aug = {
                    'intrin': cam_info['cam_intrinsic'],
                    'rot': rot,
                    'tran': tran,
                    'post_rot': np.eye(3),
                    'post_tran': np.zeros(3),
                }
                lidar2ego = np.eye(4, dtype=np.float32)
                lidar2ego[:3, :3] = Quaternion(info['lidar2ego_rotation']).rotation_matrix
                lidar2ego[:3, 3] = info['lidar2ego_translation']
                ego2img_augs.append(ego2img_aug)

                viewpad = np.eye(4)
                viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic

                lidar2img_rt = (viewpad @ lidar2cam_rt.T)
                lidar2img_rts.append(lidar2img_rt)
                # ego2cam_rt = lidar2cam_rt.T @ np.linalg.inv(lidar2ego)
                # breakpoint()
                ego2cam_r = np.linalg.inv(Quaternion(cam_info['sensor2ego_rotation']).rotation_matrix)
                ego2cam_t = cam_info['sensor2ego_translation'] @ ego2cam_r.T
                ego2cam_rt = np.eye(4)
                ego2cam_rt[:3, :3] = ego2cam_r
                ego2cam_rt[:3, 3] = -ego2cam_t.T
                ego2cam_rts.append(ego2cam_rt)
                intrinsics.append(intrinsic)

            if self.sequential:
                adjacent_type_list = []
                adjacent_id_list = []
                # beijing(dianchuang) 数据在转换时若写了真实 ego 位姿
                # (ego_pose_valid=True)，走与 qirui/nusc 相同的时序相邻帧路径：
                # 用 egoadj2egocurr 把历史帧相机外参变换到当前自车系后做多帧 BEV 融合。
                # 否则(旧数据无位姿，ego2global 为单位阵)保持"复制当前帧"的旧行为，
                # 避免用单位阵位姿把不同位置的历史帧错误对齐。waymo 维持原短路行为。
                beijing_dup = (version == "beijing") and not info.get(
                    'ego_pose_valid', False)
                seq_dup = (version == "waymo") or beijing_dup
                if seq_dup:
                    # 使用深拷贝，避免浅拷贝导致 RandomFlip3D 修改时影响所有帧
                    image_paths = copy.deepcopy(image_paths) * self.n_times
                    lidar2img_rts = [copy.deepcopy(x) for _ in range(self.n_times) for x in lidar2img_rts]
                    ego2img_augs = [copy.deepcopy(x) for _ in range(self.n_times) for x in ego2img_augs]
                    ego2cam_rts = copy.deepcopy(ego2cam_rts) * self.n_times
                for time_id in range(1, self.n_times):
                    if seq_dup:
                        break
                    if info['prev'] is None or len(info['prev'])==0:
                        adjacent = 'prev' if info['next'] is None else 'next'
                    else:
                        if self.prev_only or self.next_only: # 训练的时候是prev_only
                            adjacent = 'prev' if self.prev_only else 'next'
                        # stage: test
                        elif self.test_mode:
                            if self.test_adj_ids is not None:
                                assert len(self.test_adj_ids) == self.n_times - 1
                                select_id = self.test_adj_ids[time_id-1]
                                assert self.min_interval <= select_id <= self.max_interval
                                adjacent = {True: 'prev', False: 'next'}[select_id >= 0]
                            else:
                                adjacent = self.test_adj
                        # stage: train
                        elif self.train_adj_ids is not None:
                            assert len(self.train_adj_ids) == self.n_times - 1
                            select_id = self.train_adj_ids[time_id-1]
                            assert self.min_interval <= select_id <= self.max_interval
                            adjacent = {True: 'prev', False: 'next'}[select_id >= 0]
                        else:
                            adjacent = np.random.choice(['prev', 'next'])

                    if type(info[adjacent]) is list:
                        adj_list = self._sort_adj_nearest_first(
                            info[adjacent], adjacent)
                        # stage: test
                        if self.test_mode:
                            if len(adj_list) <= self.min_interval:
                                select_id = len(adj_list) - 1
                            elif self.test_adj_ids is not None:
                                assert len(self.test_adj_ids) == self.n_times - 1
                                select_id = self.test_adj_ids[time_id-1]
                                assert self.min_interval <= select_id <= self.max_interval
                                select_id = min(abs(select_id), len(adj_list)-1)
                            else:
                                assert self.min_interval >= 0 and self.max_interval >= 0, "single direction only here"
                                select_id_step = (self.max_interval+self.min_interval) // self.n_times
                                select_id = min(self.min_interval + select_id_step * time_id, len(adj_list)-1)
                        # stage: train
                        else:
                            if len(adj_list) <= self.min_interval:
                                select_id = len(adj_list) - 1
                            elif self.train_adj_ids is not None:
                                assert len(self.train_adj_ids) == self.n_times - 1
                                select_id = self.train_adj_ids[time_id-1]
                                assert self.min_interval <= select_id <= self.max_interval
                                select_id = min(abs(select_id), len(adj_list)-1)
                            else:
                                assert self.min_interval >= 0 and self.max_interval >= 0, "single direction only here"
                                select_id = np.random.choice([adj_id for adj_id in range(
                                    min(self.min_interval, len(adj_list)),
                                    min(self.max_interval, len(adj_list)))])
                        info_adj = adj_list[select_id]
                        if self.verbose:
                            print(' get_data_info: ', 'time_id: ', time_id, adjacent, select_id)
                    else:
                        info_adj = info[adjacent]

                    # dianchuang 早期转换脚本的 prev/next 存的是 data_infos 下标，
                    # 兼容处理：整数下标 -> 取对应 info dict
                    if isinstance(info_adj, int):
                        info_adj = self.data_infos[info_adj]

                    adjacent_type_list.append(adjacent)
                    adjacent_id_list.append(select_id)

                    egocurr2global = np.eye(4, dtype=np.float32)
                    egocurr2global[:3, :3] = Quaternion(info['ego2global_rotation']).rotation_matrix
                    egocurr2global[:3, 3] = info['ego2global_translation']
                    egoadj2global = np.eye(4, dtype=np.float32)
                    egoadj2global[:3, :3] = Quaternion(info_adj['ego2global_rotation']).rotation_matrix
                    egoadj2global[:3, 3] = info_adj['ego2global_translation']
                    # ego上一帧到当前帧的变换
                    egoadj2egocurr = np.linalg.inv(egocurr2global) @ egoadj2global

                    kws_adj = [
                        'ego2global_translation',
                        'ego2global_rotation',
                    ]
                    for cam_id, (cam_type, cam_info) in enumerate(info_adj['cams'].items()):
                        image_paths.append(cam_info['data_path'])

                        ego2img_aug = ego2img_augs[cam_id].copy()
                        mat = np.eye(4, dtype=np.float32)
                        mat[:3, :3] = ego2img_aug['rot']
                        mat[:3, 3] = ego2img_aug['tran']
                        # mat = lidaradj2lidarcurr @ mat
                        mat = egoadj2egocurr @ mat
                        ego2img_aug['rot'] = mat[:3, :3]
                        ego2img_aug['tran'] = mat[:3, 3]
                        lidar2cam_r = ego2img_aug['lidar2cam_r'] = np.linalg.inv(ego2img_aug['rot'])
                        lidar2cam_t = ego2img_aug['lidar2cam_t'] = ego2img_aug['tran'] @ ego2img_aug['lidar2cam_r'].T

                        # keep aug rts
                        ego2img_augs.append(ego2img_aug)

                        # obtain lidar to image transformation matrix
                        intrin = ego2img_aug['intrin']
                        lidar2cam_rt = np.eye(4)
                        lidar2cam_rt[:3, :3] = lidar2cam_r.T
                        lidar2cam_rt[3, :3] = -lidar2cam_t
                        viewpad = np.eye(4)
                        viewpad[:intrin.shape[0], :intrin.shape[1]] = intrin
                        lidar2img_rt = (viewpad @ lidar2cam_rt.T)
                        lidar2img_rts.append(lidar2img_rt)
                        ego2cam_rt = lidar2cam_rt.T @ np.linalg.inv(lidar2ego)
                        ego2cam_rts.append(ego2cam_rt)


                if self.verbose:
                    time_list = [0.0]
                    for i in range(self.n_times-1):
                        time = 1e-6 * (info['timestamp'] - info[adjacent_type_list[i]][adjacent_id_list[i]]['timestamp'])
                        time_list.append(time)
                    print(' get_data_info: ', 'time: ', time_list)

                info['adjacent_type'] = adjacent_type_list
                info['adjacent_id'] = adjacent_id_list

            input_dict.update(
                dict(
                    img_filename=image_paths,
                    lidar2img=lidar2img_rts,
                    lidar2img_aug=ego2img_augs,
                    intrinsic=intrinsics,
                    ego2cam=ego2cam_rts,
                    version=self.version[version]
                )
            )
            if self.sequential:
                input_dict.update(dict(info=info))

        if True:
            annos = self.get_ann_info(index, lidar2ego)
            input_dict['ann_info'] = annos
            if self.sequential:
                bbox = input_dict['ann_info']['gt_bboxes_3d'].tensor
                if 'abs' in self.speed_mode and version=='nusc':
                    bbox[:, 7:7+2] = bbox[:, 7:7+2] + torch.from_numpy(info['velo']).view(1, 2)
                if 'dis' in self.speed_mode:
                    assert self.test_time_id is not None
                    adjacent_type = info['adjacent_type'][self.test_time_id-1]
                    if adjacent_type == 'next' and not self.fix_direction:
                        bbox[:, 7:7+2] = -bbox[:, 7:7+2]
                    time = abs(input_dict['timestamp'] - 1e-6 * info[adjacent_type][self.test_time_id-1]['timestamp'])
                    bbox[:, 7:9] = bbox[:, 7:9] * time
                input_dict['ann_info']['gt_bboxes_3d'] = LiDARInstance3DBoxes(
                    bbox, box_dim=bbox.shape[-1], origin=(0.5, 0.5, 0.0))

        return input_dict

    def get_ann_info(self, index, lidar2ego):
        """Get annotation info according to the given index.

        Args:
            index (int): Index of the annotation data to get.

        Returns:
            dict: Annotation information consists of the following keys:

                - gt_bboxes_3d (:obj:`LiDARInstance3DBoxes`): \
                    3D ground truth bboxes
                - gt_labels_3d (np.ndarray): Labels of ground truths.
                - gt_names (list[str]): Class names of ground truths.
        """
        info = self.data_infos[index]
        version = info['version']

        # Copy before yaw flip: in-place negate used to invert boxes every epoch.
        # [x, y, z, l, w, h, yaw]
        gt_boxes = np.array(info['gt_boxes'], copy=True)
        if gt_boxes.size == 0:
            gt_boxes = gt_boxes.reshape(0, 7)
        else:
            gt_boxes[:, 6] = -gt_boxes[:, 6]

        if version == "nusc" or version == "qirui" or version == "nv":
            gt_boxes = transform_boxes_lidar_to_ego(gt_boxes, lidar2ego)

        gt_bboxes_3d = gt_boxes
        gt_names_3d = info['gt_names']
        gt_labels_3d = []
        for cat in gt_names_3d:
            if cat in self.CLASSES:
                gt_labels_3d.append(self.CLASSES.index(cat))
            else:
                gt_labels_3d.append(-1)
        gt_labels_3d = np.array(gt_labels_3d)

        if (version in self.ignore_velocity_versions
                and not info.get('allow_velocity_supervision', False)):
            n_box = gt_bboxes_3d.shape[0]
            fill_val = np.nan if self.mask_invalid_velocity else 0.0
            if gt_bboxes_3d.shape[-1] == 7:
                gt_velocity = np.full([n_box, 2], fill_val, dtype=np.float32)
                gt_bboxes_3d = np.concatenate([gt_bboxes_3d, gt_velocity], axis=-1)
            elif n_box > 0 and gt_bboxes_3d.shape[-1] >= 9:
                gt_bboxes_3d[:, 7:9] = fill_val
        elif version == 'qirui' or version == "nv":
            n_box = gt_bboxes_3d.shape[0]
            tok = str(info.get('token', ''))
            vel_loaded = None
            if n_box > 0 and self._vel_sidecar and tok in self._vel_sidecar:
                raw_vel = np.asarray(self._vel_sidecar[tok], dtype=np.float32)
                if raw_vel.ndim == 2 and raw_vel.shape[0] == n_box and raw_vel.shape[1] >= 2:
                    vel_loaded = raw_vel[:, :2].copy()
                    if self._vel_sidecar_frame.get(tok, 'ego') == 'lidar':
                        finite = np.all(np.isfinite(vel_loaded), axis=1)
                        if finite.any():
                            v3 = np.zeros((int(finite.sum()), 3), dtype=np.float64)
                            v3[:, :2] = vel_loaded[finite]
                            vel_loaded[finite] = (v3 @ lidar2ego[:3, :3].T)[:, :2].astype(np.float32)
            if vel_loaded is not None:
                gt_velocity = vel_loaded
                if not self.mask_invalid_velocity:
                    nan_mask = ~np.all(np.isfinite(gt_velocity), axis=1)
                    gt_velocity[nan_mask] = [0.0, 0.0]
            else:
                fill_val = np.nan if self.mask_invalid_velocity else 0.0
                gt_velocity = np.full([n_box, 2], fill_val, dtype=np.float32)
            gt_bboxes_3d = np.concatenate([gt_bboxes_3d, gt_velocity], axis=-1)
        elif version == "nusc":
            gt_velocity = info['gt_velocity']
            nan_mask = np.isnan(gt_velocity[:, 0])
            gt_velocity[nan_mask] = [0.0, 0.0]
            gt_bboxes_3d = np.concatenate([gt_bboxes_3d, gt_velocity], axis=-1)
        else:
            # beijing / dianchuang: already ego-frame 7-d or 9-d.
            n_box = gt_bboxes_3d.shape[0]
            if gt_bboxes_3d.shape[-1] == 7:
                raw_vel = info.get('gt_velocity', None)
                if raw_vel is not None and len(raw_vel) == n_box and n_box > 0:
                    gt_velocity = np.asarray(raw_vel, dtype=np.float32).reshape(n_box, 2).copy()
                else:
                    fill_val = np.nan if self.mask_invalid_velocity else 0.0
                    gt_velocity = np.full([n_box, 2], fill_val, dtype=np.float32)
                gt_bboxes_3d = np.concatenate([gt_bboxes_3d, gt_velocity], axis=-1)
            if n_box > 0 and gt_bboxes_3d.shape[-1] >= 9:
                vel_valid = info.get('gt_velocity_valid', None)
                if self.mask_invalid_velocity:
                    if vel_valid is not None and len(vel_valid) == n_box:
                        invalid = ~np.asarray(vel_valid, dtype=bool)
                        gt_bboxes_3d[invalid, 7:9] = np.nan
                else:
                    nan_mask = ~np.all(np.isfinite(gt_bboxes_3d[:, 7:9]), axis=1)
                    if nan_mask.any():
                        gt_bboxes_3d[nan_mask, 7:9] = 0.0

        # the nuscenes box center is [0.5, 0.5, 0.5], we change it to be
        # the same as KITTI (0.5, 0.5, 0)
        gt_bboxes_3d = LiDARInstance3DBoxes(
            gt_bboxes_3d,
            box_dim=gt_bboxes_3d.shape[-1],
            origin=(0.5, 0.5, 0.5)).convert_to(self.box_mode_3d)

        # Optional Step 4 pseudo-GT metadata: score weights & gray-zone ignore boxes
        n_gt = len(gt_labels_3d)
        raw_sw = info.get('gt_score_weights', None)
        if raw_sw is not None and len(raw_sw) == n_gt:
            gt_score_weights = np.asarray(raw_sw, dtype=np.float32).copy()
        else:
            gt_score_weights = np.ones((n_gt,), dtype=np.float32)

        raw_ign = info.get('gt_bboxes_ignore', None)
        if raw_ign is not None and len(raw_ign) > 0:
            gt_ign = np.array(raw_ign, dtype=np.float32, copy=True)
            if gt_ign.ndim == 2 and gt_ign.shape[1] >= 7:
                gt_ign = gt_ign[:, :7]
                gt_ign[:, 6] = -gt_ign[:, 6]
                if version in ("nusc", "qirui", "nv"):
                    gt_ign = transform_boxes_lidar_to_ego(gt_ign, lidar2ego)
            else:
                gt_ign = np.zeros((0, 7), dtype=np.float32)
        else:
            gt_ign = np.zeros((0, 7), dtype=np.float32)

        anns_results = dict(
            gt_bboxes_3d=gt_bboxes_3d,
            gt_labels_3d=gt_labels_3d,
            gt_names=gt_names_3d,
            gt_score_weights=gt_score_weights,
            gt_bboxes_ignore_3d=gt_ign,
            is_pseudo=bool(info.get('pseudo_gt', False)),
        )
        return anns_results

    def _format_bbox(self, results, jsonfile_prefix=None):
        """Convert the results to the standard format.

        Args:
            results (list[dict]): Testing results of the dataset.
            jsonfile_prefix (str): The prefix of the output jsonfile.
                You can specify the output directory/filename by
                modifying the jsonfile_prefix. Default: None.

        Returns:
            str: Path of the output json file.
        """
        nusc_annos = {}
        mapped_class_names = self.CLASSES

        print('Start to convert detection format...')
        for sample_id, det in enumerate(mmcv.track_iter_progress(results)):
            annos = []
            boxes = output_to_nusc_box(det,
                                       self.sequential,
                                       self.n_times,
                                       self.data_infos[sample_id],
                                       self.speed_mode,
                                       self.min_interval,
                                       self.max_interval,
                                       self.test_adj,
                                       self.test_time_id,
                                       self.fix_direction,
                                       self.test_adj_ids,
                                       self.verbose)
            sample_token = self.data_infos[sample_id]['token']
            boxes = lidar_nusc_box_to_global(self.data_infos[sample_id], boxes,
                                             mapped_class_names,
                                             self.eval_detection_configs,
                                             self.eval_version)
            for i, box in enumerate(boxes):
                name = mapped_class_names[box.label]
                if np.sqrt(box.velocity[0]**2 + box.velocity[1]**2) > 0.2:
                    if name in [
                            'car',
                            'construction_vehicle',
                            'bus',
                            'truck',
                            'trailer',
                    ]:
                        attr = 'vehicle.moving'
                    elif name in ['bicycle', 'motorcycle']:
                        attr = 'cycle.with_rider'
                    else:
                        attr = NuScenesDataset.DefaultAttribute[name]
                else:
                    if name in ['pedestrian']:
                        attr = 'pedestrian.standing'
                    elif name in ['bus']:
                        attr = 'vehicle.stopped'
                    else:
                        attr = NuScenesDataset.DefaultAttribute[name]

                nusc_anno = dict(
                    sample_token=sample_token,
                    translation=box.center.tolist(),
                    size=box.wlh.tolist(),
                    rotation=box.orientation.elements.tolist(),
                    velocity=box.velocity[:2].tolist(),
                    detection_name=name,
                    detection_score=box.score,
                    attribute_name=attr)
                annos.append(nusc_anno)
            nusc_annos[sample_token] = annos
        nusc_submissions = {
            'meta': self.modality,
            'results': nusc_annos,
        }

        mmcv.mkdir_or_exist(jsonfile_prefix)
        res_path = osp.join(jsonfile_prefix, 'results_nusc.json')
        print('Results writes to', res_path)
        mmcv.dump(nusc_submissions, res_path)
        return res_path

    def _evaluate_single(self,
                         result_path,
                         logger=None,
                         metric='bbox',
                         result_name='pts_bbox'):
        """Evaluation for a single model in nuScenes protocol.

        Args:
            result_path (str): Path of the result file.
            logger (logging.Logger | str | None): Logger used for printing
                related information during evaluation. Default: None.
            metric (str): Metric name used for evaluation. Default: 'bbox'.
            result_name (str): Result name in the metric prefix.
                Default: 'pts_bbox'.

        Returns:
            dict: Dictionary of evaluation details.
        """
        from nuscenes import NuScenes
        from nuscenes.eval.detection.evaluate import NuScenesEval

        output_dir = osp.join(*osp.split(result_path)[:-1])
        nusc = NuScenes(
            version=self.version, dataroot=self.data_root, verbose=False)
        eval_set_map = {
            'v1.0-mini': 'mini_val',
            'v1.0-trainval': 'val',
        }
        nusc_eval = NuScenesEval(
            nusc,
            config=self.eval_detection_configs,
            result_path=result_path,
            eval_set=eval_set_map[self.version],
            output_dir=output_dir,
            verbose=False)
        nusc_eval.main(render_curves=False)

        # record metrics
        metrics = mmcv.load(osp.join(output_dir, 'metrics_summary.json'))
        detail = dict()
        metric_prefix = f'{result_name}_NuScenes'
        for name in self.CLASSES:
            for k, v in metrics['label_aps'][name].items():
                val = float('{:.4f}'.format(v))
                detail['{}/{}_AP_dist_{}'.format(metric_prefix, name, k)] = val
            for k, v in metrics['label_tp_errors'][name].items():
                val = float('{:.4f}'.format(v))
                detail['{}/{}_{}'.format(metric_prefix, name, k)] = val
            for k, v in metrics['tp_errors'].items():
                val = float('{:.4f}'.format(v))
                detail['{}/{}'.format(metric_prefix,
                                      self.ErrNameMapping[k])] = val

        detail['{}/NDS'.format(metric_prefix)] = metrics['nd_score']
        detail['{}/mAP'.format(metric_prefix)] = metrics['mean_ap']
        return detail

    def format_results(self, results, jsonfile_prefix=None):
        """Format the results to json (standard format for COCO evaluation).

        Args:
            results (list[dict]): Testing results of the dataset.
            jsonfile_prefix (str | None): The prefix of json files. It includes
                the file path and the prefix of filename, e.g., "a/b/prefix".
                If not specified, a temp file will be created. Default: None.

        Returns:
            tuple: Returns (result_files, tmp_dir), where `result_files` is a \
                dict containing the json filepaths, `tmp_dir` is the temporal \
                directory created for saving json files when \
                `jsonfile_prefix` is not specified.
        """
        assert isinstance(results, list), 'results must be a list'
        # assert len(results) == len(self), (
        #     'The length of results is not equal to the dataset len: {} != {}'.
        #     format(len(results), len(self)))

        if jsonfile_prefix is None:
            tmp_dir = tempfile.TemporaryDirectory()
            jsonfile_prefix = osp.join(tmp_dir.name, 'results')
        else:
            tmp_dir = None

        # currently the output prediction results could be in two formats
        # 1. list of dict('boxes_3d': ..., 'scores_3d': ..., 'labels_3d': ...)
        # 2. list of dict('pts_bbox' or 'img_bbox':
        #     dict('boxes_3d': ..., 'scores_3d': ..., 'labels_3d': ...))
        # this is a workaround to enable evaluation of both formats on nuScenes
        # refer to https://github.com/open-mmlab/mmdetection3d/issues/449
        if not ('pts_bbox' in results[0] or 'img_bbox' in results[0]):
            result_files = self._format_bbox(results, jsonfile_prefix)
        else:
            # should take the inner dict out of 'pts_bbox' or 'img_bbox' dict
            result_files = dict()
            for name in results[0]:
                print(f'\nFormating bboxes of {name}')
                results_ = [out[name] for out in results]
                tmp_file_ = osp.join(jsonfile_prefix, name)
                result_files.update(
                    {name: self._format_bbox(results_, tmp_file_)})
        return result_files, tmp_dir

    def evaluate(self,
                 results,
                 metric='bbox',
                 logger=None,
                 jsonfile_prefix=None,
                 result_names=['pts_bbox'],
                 show=False,
                 out_dir=None,
                 pipeline=None):
        """Evaluation in nuScenes protocol.

        Args:
            results (list[dict]): Testing results of the dataset.
            metric (str | list[str]): Metrics to be evaluated.
            logger (logging.Logger | str | None): Logger used for printing
                related information during evaluation. Default: None.
            jsonfile_prefix (str | None): The prefix of json files. It includes
                the file path and the prefix of filename, e.g., "a/b/prefix".
                If not specified, a temp file will be created. Default: None.
            show (bool): Whether to visualize.
                Default: False.
            out_dir (str): Path to save the visualization results.
                Default: None.
            pipeline (list[dict], optional): raw data loading for showing.
                Default: None.

        Returns:
            dict[str, float]: Results of each evaluation metric.
        """
        result_files, tmp_dir = self.format_results(results, jsonfile_prefix)

        if isinstance(result_files, dict):
            results_dict = dict()
            for name in result_names:
                print('Evaluating bboxes of {}'.format(name))
                ret_dict = self._evaluate_single(result_files[name])
            results_dict.update(ret_dict)
        elif isinstance(result_files, str):
            results_dict = self._evaluate_single(result_files)

        if tmp_dir is not None:
            tmp_dir.cleanup()

        if show:
            self.show(results, out_dir, pipeline=pipeline)
        return results_dict

    def _build_default_pipeline(self):
        """Build the default pipeline for this dataset."""
        pipeline = [
            dict(
                type='LoadPointsFromFile',
                coord_type='LIDAR',
                load_dim=5,
                use_dim=5,
                file_client_args=dict(backend='disk')),
            dict(
                type='LoadPointsFromMultiSweeps',
                sweeps_num=10,
                file_client_args=dict(backend='disk')),
            dict(
                type='DefaultFormatBundle3D',
                class_names=self.CLASSES,
                with_label=False),
            dict(type='Collect3D', keys=['points'])
        ]
        return Compose(pipeline)

    def show(self, results, out_dir, show=True, pipeline=None):
        """Results visualization.

        Args:
            results (list[dict]): List of bounding boxes results.
            out_dir (str): Output directory of visualization result.
            show (bool): Visualize the results online.
            pipeline (list[dict], optional): raw data loading for showing.
                Default: None.
        """
        assert out_dir is not None, 'Expect out_dir, got none.'
        pipeline = self._get_pipeline(pipeline)
        for i, result in enumerate(results):
            if 'pts_bbox' in result.keys():
                result = result['pts_bbox']
            data_info = self.data_infos[i]
            pts_path = data_info['lidar_path']
            file_name = osp.split(pts_path)[-1].split('.')[0]
            points = self._extract_data(i, pipeline, 'points').numpy()
            # for now we convert points into depth mode
            points = Coord3DMode.convert_point(points, Coord3DMode.LIDAR,
                                               Coord3DMode.DEPTH)
            inds = result['scores_3d'] > 0.1
            gt_bboxes = self.get_ann_info(i)['gt_bboxes_3d'].tensor.numpy()
            show_gt_bboxes = Box3DMode.convert(gt_bboxes, Box3DMode.LIDAR,
                                               Box3DMode.DEPTH)
            pred_bboxes = result['boxes_3d'][inds].tensor.numpy()
            show_pred_bboxes = Box3DMode.convert(pred_bboxes, Box3DMode.LIDAR,
                                                 Box3DMode.DEPTH)
            show_result(points, show_gt_bboxes, show_pred_bboxes, out_dir,
                        file_name, show)


def output_to_nusc_box(detection, sequential, n_times, info, speed_mode,
                       min_interval, max_interval, test_adj, test_time_id,
                       fix_direction, test_adj_ids, verbose):
    """Convert the output to the box class in the nuScenes.

    Args:
        detection (dict): Detection results.

            - boxes_3d (:obj:`BaseInstance3DBoxes`): Detection bbox.
            - scores_3d (torch.Tensor): Detection scores.
            - labels_3d (torch.Tensor): Predicted box labels.

    Returns:
        list[:obj:`NuScenesBox`]: List of standard NuScenesBoxes.
    """
    box3d = detection['boxes_3d']
    scores = detection['scores_3d'].numpy()
    labels = detection['labels_3d'].numpy()

    box_gravity_center = box3d.gravity_center.numpy()
    box_dims = box3d.dims.numpy()
    box_yaw = box3d.yaw.numpy()
    # TODO: check whether this is necessary
    # with dir_offset & dir_limit in the head
    box_yaw = -box_yaw - np.pi / 2

    velocity_all = box3d.tensor[:, 7:7+2]
    if sequential:
        # choose first adj frame to calculate velocity
        if info['prev'] is None or info['next'] is None:
            adjacent = 'prev' if info['next'] is None else 'next'
        else:
            adjacent = test_adj
        if adjacent == 'next' and not fix_direction:
            velocity_all = -velocity_all
        if 'dis' in speed_mode:
            if type(info[adjacent]) is list:
                if test_adj_ids is not None:
                    assert len(test_adj_ids) == n_times - 1
                    select_id = test_adj_ids[test_time_id-1]
                    assert min_interval <= select_id <= max_interval
                    select_id = min(select_id, len(info[adjacent])-1)
                else:
                    select_id_step = (max_interval+min_interval) // n_times
                    select_id = min(min_interval + select_id_step * test_time_id, len(info[adjacent])-1)
                info_adj = info[adjacent][select_id]
                if verbose:
                    print(' output_to_nusc_box: ', test_time_id, adjacent, select_id)
            else:
                info_adj = info[adjacent]
                if verbose:
                    print('output_to_nusc_box: ', test_time_id, adjacent)
            time = abs(1e-6 * info['timestamp'] - 1e-6 * info_adj['timestamp'])
            if verbose:
                print(' output_to_nusc_box: ', 'time: ', 1e-6 * info['timestamp'] - 1e-6 * info_adj['timestamp'])
            velocity_all = velocity_all / time

    box_list = []
    for i in range(len(box3d)):
        quat = pyquaternion.Quaternion(axis=[0, 0, 1], radians=box_yaw[i])
        velocity = (*velocity_all[i, :], 0.0)
        # velo_val = np.linalg.norm(box3d[i, 7:9])
        # velo_ori = box3d[i, 6]
        # velocity = (
        # velo_val * np.cos(velo_ori), velo_val * np.sin(velo_ori), 0.0)
        box = NuScenesBox(
            box_gravity_center[i],
            box_dims[i],
            quat,
            label=labels[i],
            score=scores[i],
            velocity=velocity)
        box_list.append(box)
    return box_list


def lidar_nusc_box_to_global(info,
                             boxes,
                             classes,
                             eval_configs,
                             eval_version='detection_cvpr_2019'):
    """Convert the box from ego to global coordinate.

    Args:
        info (dict): Info for a specific sample data, including the
            calibration information.
        boxes (list[:obj:`NuScenesBox`]): List of predicted NuScenesBoxes.
        classes (list[str]): Mapped classes in the evaluation.
        eval_configs (object): Evaluation configuration object.
        eval_version (str): Evaluation version.
            Default: 'detection_cvpr_2019'

    Returns:
        list: List of standard NuScenesBoxes in the global
            coordinate.
    """
    box_list = []
    for box in boxes:
        # Move box to ego vehicle coord system
        box.rotate(pyquaternion.Quaternion(info['lidar2ego_rotation']))
        box.translate(np.array(info['lidar2ego_translation']))
        # filter det in ego.
        cls_range_map = eval_configs.class_range
        radius = np.linalg.norm(box.center[:2], 2)
        det_range = cls_range_map[classes[box.label]]
        if radius > det_range:
            continue
        # Move box to global coord system
        box.rotate(pyquaternion.Quaternion(info['ego2global_rotation']))
        box.translate(np.array(info['ego2global_translation']))
        box_list.append(box)
    return box_list

def transform_boxes_lidar_to_ego(boxes_lidar, lidar2ego):
    """
    将 Ego 系下的 GT Boxes 转换到 Lidar 系下
    参数:
        boxes_lidar: np.ndarray, 形状 [N, 7], 包含 [x, y, z, l, w, h, yaw]
        lidar2ego: np.ndarray, 形状 [4, 4], 变换矩阵 (T_lidar_ego)
    返回:
        boxes_lidar: np.ndarray, 形状 [N, 7]
    """
    # 1. 提取中心点 (x, y, z)
    xyz_ego = boxes_lidar[:, :3]
    
    # 构造齐次坐标 [N, 4] -> [x, y, z, 1]
    ones = np.ones((xyz_ego.shape[0], 1))
    xyz_homo = np.hstack([xyz_ego, ones])
    
    # 应用 4x4 变换矩阵: [N, 4] @ [4, 4].T -> [N, 4]
    # 或者直接使用 np.dot(lidar2ego, xyz_homo.T).T
    xyz_lidar = (xyz_homo @ lidar2ego.T)[:, :3]
    
    # 2. 尺寸 (l, w, h) 在刚体变换下保持不变
    lwh = boxes_lidar[:, 3:6]
    
    # 3. 转换 Yaw 角
    # 从旋转矩阵 R 中提取绕 Z 轴的旋转分量 delta_yaw
    # R = lidar2ego[:3, :3]
    # 在标准右手法则下，delta_yaw = atan2(R[1,0], R[0,0])
    delta_yaw = np.arctan2(lidar2ego[1, 0], lidar2ego[0, 0])
    
    yaw_lidar = boxes_lidar[:, 6:7] + delta_yaw
    
    # 4. 角度归一化到 [-pi, pi]
    yaw_lidar = (yaw_lidar + np.pi) % (2 * np.pi) - np.pi
    
    # 5. 拼接结果
    boxes_ego = np.concatenate([xyz_lidar, lwh, yaw_lidar], axis=1)
    
    return boxes_ego
