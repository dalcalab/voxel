import pytest
import torch
import voxel as vx

from conftest import nontrivial_geometry


@pytest.fixture
def stack(small_volume) -> vx.SliceStack:
    """
    Small random slice stack of shape (1, 14, 10, 12) with unevenly spaced slices.
    """
    stack = small_volume.as_slice_stack(2)
    matrices = stack.geometry.tensor.clone()
    matrices[7:, :3, 3] += 2 * matrices[7:, :3, 2]
    return vx.SliceStack(stack.tensor, matrices)


def test_construction() -> None:

    # 3D tensors gain a channel dimension, 4D tensors are kept as-is
    stack = vx.SliceStack(torch.rand(5, 8, 9))
    assert stack.shape == (1, 5, 8, 9)
    assert stack.baseshape == (5, 8, 9)
    assert stack.num_slices == 5
    assert vx.SliceStack(torch.rand(3, 5, 8, 9)).num_channels == 3

    with pytest.raises(ValueError):
        vx.SliceStack(torch.rand(8, 9))

    # the default geometry is a unit-spaced stack centered at the world origin
    default = vx.Volume(torch.rand(8, 9, 5)).as_slice_stack(2).geometry
    assert torch.equal(stack.geometry.tensor, default.tensor)

    # slice matrices can be provided directly
    matrices = torch.eye(4).repeat(5, 1, 1)
    assert torch.equal(vx.SliceStack(stack.tensor, matrices).geometry.tensor, matrices)

    # a geometry or matrix stack with a mismatched shape is rejected
    with pytest.raises(ValueError):
        vx.SliceStack(stack.tensor, vx.SliceStackGeometry((4, 8, 9)))
    with pytest.raises(ValueError):
        vx.SliceStack(stack.tensor, matrices[:4])


def test_shared_operations(stack) -> None:

    # shared tensor operations return a slice stack on the same geometry
    for result in (stack + 1, 2 * stack, -stack, stack > 0.5, stack.float(), stack.copy()):
        assert isinstance(result, vx.SliceStack)
        assert result.geometry is stack.geometry
    assert torch.allclose((stack + 1).tensor, stack.tensor + 1)

    # reductions over the channel axis keep the slice stack, others return tensors
    assert stack.max(dim=0).shape == stack.shape
    assert stack.sum().ndim == 0

    # masks index the underlying tensor
    assert torch.equal(stack[stack > 0.5], stack.tensor[stack.tensor > 0.5])

    detached = stack.detach().to('cpu')
    assert torch.equal(detached.geometry.tensor, stack.geometry.tensor)


def test_crop(stack) -> None:
    cropped = stack[:, 2:9:3, 1:7:2, 4:]
    assert isinstance(cropped, vx.SliceStack)
    assert cropped.shape == (1, 3, 3, 8)
    assert torch.equal(cropped.tensor, stack.tensor[:, 2:9:3, 1:7:2, 4:])

    # cropped pixels stay at the same world position
    point = torch.tensor([1.0, 2.0, 0.0])
    source = torch.tensor([1.0 + 2 * 1, 4.0 + 2, 0.0])
    for index, matrix in zip((2, 5, 8), cropped.geometry.tensor):
        expected = vx.AffineMatrix(stack.geometry.tensor[index]).map(source)
        assert torch.allclose(vx.AffineMatrix(matrix).map(point), expected, atol=1e-5)

    # slices cannot be dropped with an integer index
    with pytest.raises(ValueError):
        stack[:, 3]


def test_transform(stack) -> None:
    affine = vx.affine.compose_affine(translation=(4, 0, -3), rotation=(0, 30, 10))
    moved = stack.transform(affine)

    # only the slice matrices move
    assert moved.tensor is stack.tensor
    assert torch.allclose(moved.geometry.tensor, affine.tensor @ stack.geometry.tensor)

    # a series of affines condenses to a single affine
    chained = stack.transform(vx.TransformSeries([affine, affine.inverse()]))
    assert torch.allclose(chained.geometry.tensor, stack.geometry.tensor, atol=1e-5)

    # deformations are rejected
    field = vx.VectorField(torch.zeros(3, 4, 4, 4), space='world')
    with pytest.raises(TypeError):
        stack.transform(field)
    with pytest.raises(TypeError):
        stack.transform(vx.TransformSeries([affine, field]))


@pytest.mark.parametrize('direction', [0, 1, 2])
def test_volume_conversion(small_volume, direction) -> None:
    stack = small_volume.as_slice_stack(direction)
    assert stack.num_slices == small_volume.baseshape[direction]
    assert torch.equal(stack.tensor, small_volume.tensor.movedim(direction + 1, 1))

    # every slice pixel stays at the world position of its voxel
    grid = small_volume.geometry.grid('world').movedim(direction, 0)
    plane = vx.volume.volume_grid((*stack.baseshape[1:], 1)).squeeze(2)
    for matrix, expected in zip(stack.geometry.tensor, grid):
        assert torch.allclose(vx.AffineMatrix(matrix).map(plane), expected, atol=1e-4)

    # the slice thickness spans the voxel spacing along the slice direction
    thickness = stack.geometry.tensor[:, :3, 2].norm(dim=1)
    assert torch.allclose(thickness, small_volume.geometry.spacing[direction].expand(len(thickness)), atol=1e-5)


def test_volume_conversion_default_direction(small_volume) -> None:

    # slices default to the slice direction of the geometry
    assert small_volume.as_slice_stack().num_slices == 12
    explicit = vx.VolumeGeometry(small_volume.baseshape, small_volume.geometry, slice_direction=2)
    assert small_volume.new(small_volume.tensor, explicit).as_slice_stack().num_slices == 14


@pytest.mark.parametrize('name', ['zeros_like', 'ones_like', 'rand_like', 'randn_like'])
def test_like_factories(stack, name) -> None:
    created = getattr(stack.geometry, name)(channels=2, dtype=torch.float64)
    assert isinstance(created, vx.SliceStack)
    assert created.num_channels == 2
    assert created.dtype == torch.float64
    assert created.geometry is stack.geometry

    # the slice stack methods default to the current channel count
    created = getattr(stack, name)()
    assert isinstance(created, vx.SliceStack)
    assert created.shape == stack.shape
    assert created.geometry is stack.geometry


def test_full_like(stack) -> None:
    created = stack.full_like(3.5, channels=2)
    assert isinstance(created, vx.SliceStack)
    assert created.num_channels == 2
    assert bool((created.tensor == 3.5).all())


def concatenate(*stacks) -> vx.SliceStack:
    """
    Slice stack holding the slices of multiple slice stacks.
    """
    tensor = torch.cat([s.tensor for s in stacks], dim=1)
    return vx.SliceStack(tensor, torch.cat([s.geometry.tensor for s in stacks]))


def test_slice_properties(small_volume) -> None:
    geometry = small_volume.as_slice_stack(2).geometry

    # normals point along the slice thickness
    axis = small_volume.geometry.tensor[:3, 2]
    assert torch.allclose(geometry.normals, (axis / axis.norm()).expand(14, 3), atol=1e-5)
    assert torch.allclose(geometry.thickness, torch.full((14,), 0.8), atol=1e-5)
    assert torch.allclose(geometry.centers.mean(0), small_volume.geometry.center, atol=1e-4)


def test_split_orientation(small_volume) -> None:
    uniform = small_volume.as_slice_stack(2)
    rotated = uniform.transform(vx.affine.compose_affine(rotation=(0, 20, 0)))
    stack = concatenate(uniform, rotated)

    # differently oriented slices form separate blocks
    blocks = stack.split()
    assert [block.num_slices for block in blocks] == [14, 14]
    assert torch.equal(blocks[1].tensor, rotated.tensor)
    assert torch.equal(blocks[1].geometry.tensor, rotated.geometry.tensor)

    # unless the angle tolerance allows it or is disabled
    assert len(stack[:, [0, 20]].split(angle=30)) == 1
    assert len(stack[:, [0, 20]].split(angle=None, gap=None)) == 1

    # slices are grouped and sorted regardless of their order in the slice stack
    order = torch.randperm(28)
    blocks = stack[:, order].split()
    start = int(order[0]) // 14 * 14
    assert torch.equal(blocks[0].geometry.tensor, stack[:, start:start + 14].geometry.tensor)


def test_split_gap(small_volume) -> None:
    uniform = small_volume.as_slice_stack(2)

    # a block is cut where too much space is left uncovered between slices
    stack = uniform[:, [0, 1, 2, 3, 4, 10, 11, 12, 13]]
    assert [block.num_slices for block in stack.split()] == [5, 4]
    assert len(stack.split(gap=6)) == 1
    assert len(stack.split(gap=None)) == 1

    # without coverage, distances are instead relative to their median
    sparse = uniform[:, ::4]
    assert len(sparse.split()) == 4
    assert len(sparse.split(coverage=False)) == 1
    assert [block.num_slices for block in stack.split(coverage=False)] == [5, 4]

    # repeated slice positions are not supported
    with pytest.raises(ValueError):
        concatenate(uniform, uniform).split()


@pytest.mark.parametrize('direction', [0, 1, 2])
def test_as_volume_round_trip(small_volume, direction) -> None:
    dims = [d for d in range(3) if d != direction] + [direction]
    expected = small_volume.tensor.permute(0, *[d + 1 for d in dims])

    # a uniform slice stack converts back to the same grid
    volume = small_volume.as_slice_stack(direction).as_volume()
    assert volume.geometry.slice_direction == 2
    assert torch.allclose(volume.geometry.tensor, small_volume.geometry.tensor[:, [*dims, 3]], atol=1e-4)
    assert torch.allclose(volume.tensor, expected, atol=1e-4)

    # as does a shuffled one
    shuffled = small_volume.as_slice_stack(direction)[:, torch.randperm(expected.shape[-1])]
    assert torch.allclose(shuffled.as_volume().tensor, expected, atol=1e-4)


def test_as_volume_uneven_spacing(small_volume) -> None:
    stack = small_volume.as_slice_stack(2)[:, [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13]]

    # a missing slice is linearly interpolated from its neighbors
    volume = stack.as_volume()
    assert volume.baseshape == (10, 12, 14)
    assert torch.allclose(volume.tensor[..., 5:], small_volume.tensor[..., 5:], atol=1e-4)
    between = (small_volume.tensor[..., 3] + small_volume.tensor[..., 5]) / 2
    assert torch.allclose(volume.tensor[..., 4], between, atol=1e-4)

    # the slice spacing of the grid is configurable
    assert stack.as_volume(spacing='max').baseshape == (10, 12, 8)
    assert stack.as_volume(spacing=0.4).baseshape == (10, 12, 27)
    with pytest.raises(ValueError):
        stack.as_volume(spacing='mode')

    # nearest sampling preserves the data type
    labels = (small_volume * 10).int()
    nearest = labels.as_slice_stack(2).as_volume(mode='nearest')
    assert nearest.dtype == torch.int32
    assert torch.equal(nearest.tensor, labels.tensor)


def test_uniformity(small_volume) -> None:
    stack = small_volume.as_slice_stack(2)
    assert stack.geometry.is_uniform()
    assert stack[:, 3:9, 2:, ::2].geometry.is_uniform()
    assert vx.SliceStack(torch.rand(1, 8, 9)).geometry.is_uniform()

    # slices must be in order, evenly spaced, and share their in-plane axes
    assert not stack[:, torch.randperm(14)].geometry.is_uniform()
    assert not stack[:, [0, 1, 2, 4, 5]].geometry.is_uniform()
    matrices = stack.geometry.tensor.clone()
    matrices[3, :3, 0] *= 1.5
    assert not vx.SliceStackGeometry(stack.baseshape, matrices).is_uniform()
    assert not vx.SliceStackGeometry(stack.baseshape, matrices[:1].repeat(14, 1, 1)).is_uniform()

    # a uniform slice stack converts to a volume without interpolation
    assert torch.equal(stack.as_volume().tensor, small_volume.tensor)
    assert torch.equal(stack[:, torch.randperm(14)].as_volume().tensor, small_volume.tensor)

    # even when the slices are thinner than their spacing
    assert stack[:, ::2].geometry.is_uniform()
    assert vx.volumes_equal(stack[:, ::2].as_volume(), small_volume[..., ::2], geom_tol=1e-4)


def test_resample_like(small_volume) -> None:
    stack = small_volume.as_slice_stack(2)
    assert torch.allclose(stack.resample_like(small_volume).tensor, small_volume.tensor, atol=1e-4)

    # a uniform slice stack is resampled as a volume
    target = small_volume.geometry.rotate(7, -4, 12, 'world').shift(0.3, -0.2, 0.4, 'world')
    expected = small_volume.resample_like(target, padding_mode='fill', fill=-1)
    assert torch.equal(stack.resample_like(target, fill=-1).tensor, expected.tensor)

    # sampling the slices directly interpolates the same inside the grid
    resampled = stack.sample(target.grid('world'), fill=-1).movedim(-1, 0)
    coords = small_volume.geometry.inverse().map(target.grid('world'))
    interior = ((coords >= 0) & (coords <= torch.tensor(small_volume.baseshape) - 1)).all(-1)
    assert interior.any() and not interior.all()
    assert torch.allclose(resampled[:, interior], expected.tensor[:, interior], atol=1e-4)

    # slices shifted in-plane are still sampled at their own pixels
    matrices = stack.geometry.tensor.clone()
    matrices[1::2, :3, 3] += 2 * matrices[1::2, :3, 0]
    shifted = vx.SliceStack(stack.tensor, matrices)[:, :, 2:].resample_like(small_volume[:, 2:])
    assert torch.allclose(shifted.tensor[..., ::2], small_volume.tensor[:, 2:, :, ::2], atol=1e-4)
    assert torch.allclose(shifted.tensor[:, 2:, :, 1::2], small_volume.tensor[:, 2:-2, :, 1::2], atol=1e-4)

    # voxels beyond the slice extents are filled
    outside = ((coords < -0.5) | (coords > torch.tensor(small_volume.baseshape) - 0.5)).any(-1)
    assert bool((resampled[:, outside] == -1).all())


def test_resample_blocks() -> None:
    volume = vx.Volume(torch.rand(12, 12, 12), nontrivial_geometry((12, 12, 12)))
    stack = concatenate(volume.as_slice_stack(2), volume.as_slice_stack(0))
    assert len(stack.split()) == 2

    # overlapping blocks are averaged
    assert torch.allclose(stack.resample_like(volume).tensor, volume.tensor, atol=1e-4)
    doubled = concatenate(volume.as_slice_stack(2), (volume * 3).as_slice_stack(0))
    assert torch.allclose(doubled.resample_like(volume).tensor, volume.tensor * 2, atol=1e-4)

    # the single volume is aligned with the largest block
    assert vx.geometries_equal(stack[:, :-1].as_volume().geometry, volume.geometry, tol=1e-4)


def test_split_into_volumes(small_volume) -> None:
    stack = small_volume.as_slice_stack(2)[:, [0, 1, 2, 3, 4, 10, 11, 12, 13]]
    lower, upper = stack.split_into_volumes()
    assert vx.volumes_equal(lower, small_volume[..., :5], vol_tol=1e-4, geom_tol=1e-4)
    assert vx.volumes_equal(upper, small_volume[..., 10:], vol_tol=1e-4, geom_tol=1e-4)

    # a single volume leaves the gap between the blocks unfilled
    volume = stack.as_volume(fill=-1)
    assert volume.baseshape == (10, 12, 14)
    assert bool((volume.tensor[..., 5:10] == -1).all())
    assert torch.allclose(volume.tensor[..., 10:], small_volume.tensor[..., 10:], atol=1e-4)


def test_as_volume_tilt(small_volume) -> None:
    stack = small_volume.as_slice_stack(2)

    # shift each slice in-plane in proportion to its index
    matrices = stack.geometry.tensor.clone()
    matrices[:, :3, 3] += torch.arange(14).unsqueeze(1) * 0.3 * matrices[0, :3, 0]
    tilted = vx.SliceStack(stack.tensor, matrices)
    assert len(tilted.split()) == 1

    # by default, the slice stack is resampled onto a wider orthogonal grid
    volume = tilted.as_volume()
    assert volume.baseshape == (14, 12, 14)
    axis = volume.geometry.tensor[:3, 2]
    assert torch.allclose(axis / axis.norm(), tilted.geometry.normals[0], atol=1e-5)

    # preserving the tilt keeps the slice stack as a sheared volume without interpolation
    volume = tilted.as_volume(preserve_tilt=True)
    assert torch.equal(volume.tensor, small_volume.tensor)
    assert torch.allclose(volume.geometry.tensor[:3, 2], tilted.geometry.step, atol=1e-5)
    assert torch.equal(tilted.split_into_volumes(preserve_tilt=True)[0].tensor, small_volume.tensor)

    # a missing slice is then interpolated between the same pixels of its neighbors
    volume = tilted[:, [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13]].as_volume(preserve_tilt=True)
    assert volume.baseshape == (10, 12, 14)
    between = (small_volume.tensor[..., 3] + small_volume.tensor[..., 5]) / 2
    assert torch.allclose(volume.tensor[..., 4], between, atol=1e-4)
