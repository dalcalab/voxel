import pytest
import torch
import voxel as vx

from conftest import nontrivial_geometry


@pytest.fixture
def series(small_volume) -> vx.Series:
    """
    Small random series of shape (1, 14, 10, 12) with unevenly spaced slices.
    """
    series = small_volume.as_series(2)
    matrices = series.geometry.tensor.clone()
    matrices[7:, :3, 3] += 2 * matrices[7:, :3, 2]
    return vx.Series(series.tensor, matrices)


def test_construction() -> None:

    # 3D tensors gain a channel dimension, 4D tensors are kept as-is
    series = vx.Series(torch.rand(5, 8, 9))
    assert series.shape == (1, 5, 8, 9)
    assert series.baseshape == (5, 8, 9)
    assert series.num_slices == 5
    assert vx.Series(torch.rand(3, 5, 8, 9)).num_channels == 3

    with pytest.raises(ValueError):
        vx.Series(torch.rand(8, 9))

    # the default geometry is a unit-spaced stack centered at the world origin
    default = vx.Volume(torch.rand(8, 9, 5)).as_series(2).geometry
    assert torch.equal(series.geometry.tensor, default.tensor)

    # slice matrices can be provided directly
    matrices = torch.eye(4).repeat(5, 1, 1)
    assert torch.equal(vx.Series(series.tensor, matrices).geometry.tensor, matrices)

    # a geometry or matrix stack with a mismatched shape is rejected
    with pytest.raises(ValueError):
        vx.Series(series.tensor, vx.SeriesGeometry((4, 8, 9)))
    with pytest.raises(ValueError):
        vx.Series(series.tensor, matrices[:4])


def test_shared_operations(series) -> None:

    # shared tensor operations return a series on the same geometry
    for result in (series + 1, 2 * series, -series, series > 0.5, series.float(), series.copy()):
        assert isinstance(result, vx.Series)
        assert result.geometry is series.geometry
    assert torch.allclose((series + 1).tensor, series.tensor + 1)

    # reductions over the channel axis keep the series, others return tensors
    assert series.max(dim=0).shape == series.shape
    assert series.sum().ndim == 0

    # masks index the underlying tensor
    assert torch.equal(series[series > 0.5], series.tensor[series.tensor > 0.5])

    detached = series.detach().to('cpu')
    assert torch.equal(detached.geometry.tensor, series.geometry.tensor)


def test_crop(series) -> None:
    cropped = series[:, 2:9:3, 1:7:2, 4:]
    assert isinstance(cropped, vx.Series)
    assert cropped.shape == (1, 3, 3, 8)
    assert torch.equal(cropped.tensor, series.tensor[:, 2:9:3, 1:7:2, 4:])

    # cropped pixels stay at the same world position
    point = torch.tensor([1.0, 2.0, 0.0])
    source = torch.tensor([1.0 + 2 * 1, 4.0 + 2, 0.0])
    for index, matrix in zip((2, 5, 8), cropped.geometry.tensor):
        expected = vx.AffineMatrix(series.geometry.tensor[index]).map(source)
        assert torch.allclose(vx.AffineMatrix(matrix).map(point), expected, atol=1e-5)

    # slices cannot be dropped with an integer index
    with pytest.raises(ValueError):
        series[:, 3]


def test_transform(series) -> None:
    affine = vx.affine.compose_affine(translation=(4, 0, -3), rotation=(0, 30, 10))
    moved = series.transform(affine)

    # only the slice matrices move
    assert moved.tensor is series.tensor
    assert torch.allclose(moved.geometry.tensor, affine.tensor @ series.geometry.tensor)

    # a series of affines condenses to a single affine
    chained = series.transform(vx.TransformSeries([affine, affine.inverse()]))
    assert torch.allclose(chained.geometry.tensor, series.geometry.tensor, atol=1e-5)

    # deformations are rejected
    field = vx.VectorField(torch.zeros(3, 4, 4, 4), space='world')
    with pytest.raises(TypeError):
        series.transform(field)
    with pytest.raises(TypeError):
        series.transform(vx.TransformSeries([affine, field]))


@pytest.mark.parametrize('direction', [0, 1, 2])
def test_volume_conversion(small_volume, direction) -> None:
    series = small_volume.as_series(direction)
    assert series.num_slices == small_volume.baseshape[direction]
    assert torch.equal(series.tensor, small_volume.tensor.movedim(direction + 1, 1))

    # every slice pixel stays at the world position of its voxel
    grid = small_volume.geometry.grid('world').movedim(direction, 0)
    plane = vx.volume.volume_grid((*series.baseshape[1:], 1)).squeeze(2)
    for matrix, expected in zip(series.geometry.tensor, grid):
        assert torch.allclose(vx.AffineMatrix(matrix).map(plane), expected, atol=1e-4)

    # the slice thickness spans the voxel spacing along the slice direction
    thickness = series.geometry.tensor[:, :3, 2].norm(dim=1)
    assert torch.allclose(thickness, small_volume.geometry.spacing[direction].expand(len(thickness)), atol=1e-5)


def test_volume_conversion_default_direction(small_volume) -> None:

    # slices default to the slice direction of the geometry
    assert small_volume.as_series().num_slices == 12
    explicit = vx.VolumeGeometry(small_volume.baseshape, small_volume.geometry, slice_direction=2)
    assert small_volume.new(small_volume.tensor, explicit).as_series().num_slices == 14


@pytest.mark.parametrize('name', ['zeros_like', 'ones_like', 'rand_like', 'randn_like'])
def test_like_factories(series, name) -> None:
    created = getattr(series.geometry, name)(channels=2, dtype=torch.float64)
    assert isinstance(created, vx.Series)
    assert created.num_channels == 2
    assert created.dtype == torch.float64
    assert created.geometry is series.geometry

    # the series methods default to the current channel count
    created = getattr(series, name)()
    assert isinstance(created, vx.Series)
    assert created.shape == series.shape
    assert created.geometry is series.geometry


def test_full_like(series) -> None:
    created = series.full_like(3.5, channels=2)
    assert isinstance(created, vx.Series)
    assert created.num_channels == 2
    assert bool((created.tensor == 3.5).all())


def concatenate(*series) -> vx.Series:
    """
    Series holding the slices of multiple series.
    """
    tensor = torch.cat([s.tensor for s in series], dim=1)
    return vx.Series(tensor, torch.cat([s.geometry.tensor for s in series]))


def test_slice_properties(small_volume) -> None:
    geometry = small_volume.as_series(2).geometry

    # normals point along the slice thickness
    axis = small_volume.geometry.tensor[:3, 2]
    assert torch.allclose(geometry.normals, (axis / axis.norm()).expand(14, 3), atol=1e-5)
    assert torch.allclose(geometry.thickness, torch.full((14,), 0.8), atol=1e-5)
    assert torch.allclose(geometry.centers.mean(0), small_volume.geometry.center, atol=1e-4)


def test_split_orientation(small_volume) -> None:
    stack = small_volume.as_series(2)
    rotated = stack.transform(vx.affine.compose_affine(rotation=(0, 20, 0)))
    series = concatenate(stack, rotated)

    # differently oriented slices form separate blocks
    blocks = series.split()
    assert [block.num_slices for block in blocks] == [14, 14]
    assert torch.equal(blocks[1].tensor, rotated.tensor)
    assert torch.equal(blocks[1].geometry.tensor, rotated.geometry.tensor)

    # unless the angle tolerance allows it or is disabled
    assert len(series[:, [0, 20]].split(angle=30)) == 1
    assert len(series[:, [0, 20]].split(angle=None, gap=None)) == 1

    # slices are grouped and sorted regardless of their order in the series
    order = torch.randperm(28)
    blocks = series[:, order].split()
    start = int(order[0]) // 14 * 14
    assert torch.equal(blocks[0].geometry.tensor, series[:, start:start + 14].geometry.tensor)


def test_split_gap(small_volume) -> None:
    stack = small_volume.as_series(2)

    # a block is cut where too much space is left uncovered between slices
    series = stack[:, [0, 1, 2, 3, 4, 10, 11, 12, 13]]
    assert [block.num_slices for block in series.split()] == [5, 4]
    assert len(series.split(gap=6)) == 1
    assert len(series.split(gap=None)) == 1

    # without coverage, distances are instead relative to their median
    sparse = stack[:, ::4]
    assert len(sparse.split()) == 4
    assert len(sparse.split(coverage=False)) == 1
    assert [block.num_slices for block in series.split(coverage=False)] == [5, 4]

    # repeated slice positions are not supported
    with pytest.raises(ValueError):
        concatenate(stack, stack).split()


@pytest.mark.parametrize('direction', [0, 1, 2])
def test_as_volume_round_trip(small_volume, direction) -> None:
    dims = [d for d in range(3) if d != direction] + [direction]
    expected = small_volume.tensor.permute(0, *[d + 1 for d in dims])

    # a uniform stack converts back to the same grid
    volume = small_volume.as_series(direction).as_volume()
    assert volume.geometry.slice_direction == 2
    assert torch.allclose(volume.geometry.tensor, small_volume.geometry.tensor[:, [*dims, 3]], atol=1e-4)
    assert torch.allclose(volume.tensor, expected, atol=1e-4)

    # as does a shuffled one
    shuffled = small_volume.as_series(direction)[:, torch.randperm(expected.shape[-1])]
    assert torch.allclose(shuffled.as_volume().tensor, expected, atol=1e-4)


def test_as_volume_uneven_spacing(small_volume) -> None:
    series = small_volume.as_series(2)[:, [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13]]

    # a missing slice is linearly interpolated from its neighbors
    volume = series.as_volume()
    assert volume.baseshape == (10, 12, 14)
    assert torch.allclose(volume.tensor[..., 5:], small_volume.tensor[..., 5:], atol=1e-4)
    between = (small_volume.tensor[..., 3] + small_volume.tensor[..., 5]) / 2
    assert torch.allclose(volume.tensor[..., 4], between, atol=1e-4)

    # the slice spacing of the grid is configurable
    assert series.as_volume(spacing='max').baseshape == (10, 12, 8)
    assert series.as_volume(spacing=0.4).baseshape == (10, 12, 27)
    with pytest.raises(ValueError):
        series.as_volume(spacing='mode')

    # nearest sampling preserves the data type
    labels = (small_volume * 10).int()
    nearest = labels.as_series(2).as_volume(mode='nearest')
    assert nearest.dtype == torch.int32
    assert torch.equal(nearest.tensor, labels.tensor)


def test_uniformity(small_volume) -> None:
    series = small_volume.as_series(2)
    assert series.geometry.is_uniform()
    assert series[:, 3:9, 2:, ::2].geometry.is_uniform()
    assert vx.Series(torch.rand(1, 8, 9)).geometry.is_uniform()

    # slices must be in order, evenly spaced, and share their in-plane axes
    assert not series[:, torch.randperm(14)].geometry.is_uniform()
    assert not series[:, [0, 1, 2, 4, 5]].geometry.is_uniform()
    matrices = series.geometry.tensor.clone()
    matrices[3, :3, 0] *= 1.5
    assert not vx.SeriesGeometry(series.baseshape, matrices).is_uniform()
    assert not vx.SeriesGeometry(series.baseshape, matrices[:1].repeat(14, 1, 1)).is_uniform()

    # a uniform series converts to a volume without interpolation
    assert torch.equal(series.as_volume().tensor, small_volume.tensor)
    assert torch.equal(series[:, torch.randperm(14)].as_volume().tensor, small_volume.tensor)

    # even when the slices are thinner than their spacing
    assert series[:, ::2].geometry.is_uniform()
    assert vx.volumes_equal(series[:, ::2].as_volume(), small_volume[..., ::2], geom_tol=1e-4)


def test_resample_like(small_volume) -> None:
    series = small_volume.as_series(2)
    assert torch.allclose(series.resample_like(small_volume).tensor, small_volume.tensor, atol=1e-4)

    # a uniform series is resampled as a volume
    target = small_volume.geometry.rotate(7, -4, 12, 'world').shift(0.3, -0.2, 0.4, 'world')
    expected = small_volume.resample_like(target, padding_mode='fill', fill=-1)
    assert torch.equal(series.resample_like(target, fill=-1).tensor, expected.tensor)

    # sampling the slices directly interpolates the same inside the grid
    resampled = series.sample(target.grid('world'), fill=-1).movedim(-1, 0)
    coords = small_volume.geometry.inverse().map(target.grid('world'))
    interior = ((coords >= 0) & (coords <= torch.tensor(small_volume.baseshape) - 1)).all(-1)
    assert interior.any() and not interior.all()
    assert torch.allclose(resampled[:, interior], expected.tensor[:, interior], atol=1e-4)

    # slices shifted in-plane are still sampled at their own pixels
    matrices = series.geometry.tensor.clone()
    matrices[1::2, :3, 3] += 2 * matrices[1::2, :3, 0]
    shifted = vx.Series(series.tensor, matrices)[:, :, 2:].resample_like(small_volume[:, 2:])
    assert torch.allclose(shifted.tensor[..., ::2], small_volume.tensor[:, 2:, :, ::2], atol=1e-4)
    assert torch.allclose(shifted.tensor[:, 2:, :, 1::2], small_volume.tensor[:, 2:-2, :, 1::2], atol=1e-4)

    # voxels beyond the slice extents are filled
    outside = ((coords < -0.5) | (coords > torch.tensor(small_volume.baseshape) - 0.5)).any(-1)
    assert bool((resampled[:, outside] == -1).all())


def test_resample_blocks() -> None:
    volume = vx.Volume(torch.rand(12, 12, 12), nontrivial_geometry((12, 12, 12)))
    series = concatenate(volume.as_series(2), volume.as_series(0))
    assert len(series.split()) == 2

    # overlapping blocks are averaged
    assert torch.allclose(series.resample_like(volume).tensor, volume.tensor, atol=1e-4)
    doubled = concatenate(volume.as_series(2), (volume * 3).as_series(0))
    assert torch.allclose(doubled.resample_like(volume).tensor, volume.tensor * 2, atol=1e-4)

    # the single volume is aligned with the largest block
    assert vx.geometries_equal(series[:, :-1].as_volume().geometry, volume.geometry, tol=1e-4)


def test_split_into_volumes(small_volume) -> None:
    series = small_volume.as_series(2)[:, [0, 1, 2, 3, 4, 10, 11, 12, 13]]
    lower, upper = series.split_into_volumes()
    assert vx.volumes_equal(lower, small_volume[..., :5], vol_tol=1e-4, geom_tol=1e-4)
    assert vx.volumes_equal(upper, small_volume[..., 10:], vol_tol=1e-4, geom_tol=1e-4)

    # a single volume leaves the gap between the blocks unfilled
    volume = series.as_volume(fill=-1)
    assert volume.baseshape == (10, 12, 14)
    assert bool((volume.tensor[..., 5:10] == -1).all())
    assert torch.allclose(volume.tensor[..., 10:], small_volume.tensor[..., 10:], atol=1e-4)


def test_as_volume_tilt(small_volume) -> None:
    series = small_volume.as_series(2)

    # shift each slice in-plane in proportion to its index
    matrices = series.geometry.tensor.clone()
    matrices[:, :3, 3] += torch.arange(14).unsqueeze(1) * 0.3 * matrices[0, :3, 0]
    tilted = vx.Series(series.tensor, matrices)
    assert len(tilted.split()) == 1

    # by default, the stack is resampled onto a wider orthogonal grid
    volume = tilted.as_volume()
    assert volume.baseshape == (14, 12, 14)
    axis = volume.geometry.tensor[:3, 2]
    assert torch.allclose(axis / axis.norm(), tilted.geometry.normals[0], atol=1e-5)

    # preserving the tilt keeps the stack as a sheared volume without interpolation
    volume = tilted.as_volume(preserve_tilt=True)
    assert torch.equal(volume.tensor, small_volume.tensor)
    assert torch.allclose(volume.geometry.tensor[:3, 2], tilted.geometry.step, atol=1e-5)
    assert torch.equal(tilted.split_into_volumes(preserve_tilt=True)[0].tensor, small_volume.tensor)

    # a missing slice is then interpolated between the same pixels of its neighbors
    volume = tilted[:, [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13]].as_volume(preserve_tilt=True)
    assert volume.baseshape == (10, 12, 14)
    between = (small_volume.tensor[..., 3] + small_volume.tensor[..., 5]) / 2
    assert torch.allclose(volume.tensor[..., 4], between, atol=1e-4)
