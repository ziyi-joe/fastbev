# The 2D DAL graph rewrites three bilinear upsamples to domain "bst", opset 1.
# python_ref that ships the official converter is pyarmor-locked to Python 3.7.
# These nodes are still bilinear / pytorch_half_pixel, so the ONNX Resize
# converter is the right float stand-in while hardware ops stay off.
from onnx2torch.node_converters.registry import add_converter, get_converter

_ONNX_RESIZE = get_converter(operation_type='Resize', version=13)


@add_converter(operation_type='Resize', version=1, domain='bst')
def bst_resize(node, graph):
    return _ONNX_RESIZE(node, graph)
