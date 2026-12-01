"""
Mapping of image voxel coordinates to world space.
"""

from __future__ import annotations

import math
import warnings
import torch
import voxel as vx


class VolumeGeometry(vx.AffineMatrix):
    """
    Geometry representing the linear relationship between volumetric
    image coordinates and a three-dimensional world space.
    """

    def __init__(self,
        baseshape: torch.Size,
        matrix: vx.AffineMatrix | None = None,
        slice_direction: int | None = None,
        device: torch.device | None = None) -> None:
        """
        Args:
            baseshape (Size): The spatial shape (3D dimensions) of the acquisition.
            matrix (AffineMatrix, optional): Affine matrix representing a voxel-to-world
                coordinate transform. If None, it defaults to a shifted identity in
                which the image volume is centered at the world origin.
            slice_direction (int, optional): Voxel-space index representing the dimension
                of slice direction, also known as the through-plane acquisition direction.
                If None, the direction is inferred from the largest voxel spacing.
            device (device, optional): Device to store the matrix on.
        """
        if matrix is None:
            matrix = torch.eye(4, device=device)
            matrix[:3, -1] = -(torch.tensor(baseshape, device=device) - 1) / 2
        super().__init__(matrix, device)
        self._baseshape = torch.Size(baseshape)
        self._explicit_slice_direction = slice_direction

        # the IO 'reference' is used to cache information that is supported by an original image
        # file but not by this class. for example, it is useful for loading and saving file
        # formats that do not explicitly represent the geometry with a voxel-to-world matrix,
        # such as the MGH format. at save-time, if the geometry encoded by this class is similar
        # to that of a cached reference, we instead use the reference header information while
        # saving. this avoids the floating point drift that would otherwise occur during successive
        # reads and writes. this class will propagate any included reference information for
        # functions in which the underlying geometry does not change
        self.reference = {}

    def __setitem__(self, indexing, item):
        """
        Prevents modification of the matrix tensor.
        """
        raise AttributeError('VolumeGeometry matrix is read-only')

    @property
    def device(self) -> torch.device:
        """
        Device of the matrix tensor.
        """
        return self.tensor.device

    @property
    def baseshape(self) -> torch.Size:
        """
        Spatial shape (3D dimensions) of the acquisition.
        """
        return self._baseshape

    def _from_new_properties(self,
        baseshape: torch.Size | None = None,
        matrix: torch.Tensor | None = None,
        keep_explicit_slice_direction: bool = True,
        keep_reference: bool = False,
        ) -> VolumeGeometry:
        """
        A private utility to construct a new geometry with certain propagated information.
        """
        geometry = VolumeGeometry(
            baseshape=self.baseshape if baseshape is None else baseshape,
            matrix=self.tensor if matrix is None else matrix,
            slice_direction=self._explicit_slice_direction if keep_explicit_slice_direction else None)

        # shallow copy of the reference cache
        if keep_reference:
            geometry.reference = self.reference.copy()

        return geometry

    def _from_tensor_with_new_properties(self, tensor: torch.Tensor) -> VolumeGeometry:
        """
        A necessary utility to reimplement when subclassing the AffineMatrix in order to
        support methods such as matrix tensor detaching, device moving, etc.
        """
        return self._from_new_properties(matrix=tensor, keep_reference=True)

    def numel(self) -> int:
        """
        Number of baseshape elements in the acquisition volume.
        """
        return self.baseshape.numel()

    @vx.caching.cached
    def spacing(self) -> torch.Tensor:
        """
        Spacing between voxel centers.
        """
        return torch.linalg.qr(self[:3, :3])[1].diagonal().abs()
 
    @vx.caching.cached
    def slice_direction(self) -> int:
        """
        Index representing the dimension of the slice acquisition
        direction, or through-plane, direction of the acquisition.
        """
        if self._explicit_slice_direction is not None:
            return self._explicit_slice_direction
        else:
            return self.spacing.argmax()

    @property
    def slice_direction_is_explicit(self) -> bool:
        """
        Whether or not the slice direction was explicitly set at
        construction or inferred through heuristics.
        """
        return self._explicit_slice_direction is not None

    @vx.caching.cached
    def in_plane_directions(self) -> list:
        """
        List of two indices representing the dimensions of the in-plane
        acquisition directions, which are orthogonal to the slice direction.
        """
        return [d for d in range(3) if d != self.slice_direction]

    @vx.caching.cached
    def slice_spacing(self) -> torch.Tensor:
        """
        Spacing (separation) between slices.
        """
        return self.spacing[self.slice_direction]

    @vx.caching.cached
    def in_plane_spacing(self) -> torch.Tensor:
        """
        Spacings between voxel centers in the in-plane directions.
        """
        return self.spacing[self.in_plane_directions]

    @vx.caching.cached
    def spacing_ratio(self) -> torch.Tensor:
        """
        Ratio of slice spacing to in-plane spacing.
        """
        return self.slice_spacing / self.in_plane_spacing.mean()

    def is_isotropic(self, rtol: float = 1e-2) -> bool:
        """
        Determine if voxel spacing is isotropic within a relative tolerance.

        Args:
            rtol (float): Relative tolerance of difference across spacings.

        Returns:
            bool: True if isotropic spacing.
        """
        mean = self.in_plane_spacing.mean()
        return self.spacing.allclose(mean, atol=0, rtol=rtol)

    @vx.caching.cached
    def orientation(self) -> Orientation:
        """
        Anatomical orientation of the voxel coordinate system.
        """
        return Orientation(self)

    @vx.caching.cached
    def fov(self) -> torch.Tensor:
        """
        Acquisition field of view in world coordinate space.
        """
        return self.voxel_to_world_units(torch.tensor(self.baseshape, device=self.device))

    @vx.caching.cached
    def origin(self) -> torch.Tensor:
        """
        Origin coordinate of the acquisition grid in world space.
        """
        return self.map(torch.zeros(3, device=self.device))

    @vx.caching.cached
    def center(self) -> torch.Tensor:
        """
        Center coordinate of the acquisition grid in world space.
        """
        return self.map((torch.tensor(self.baseshape, device=self.device) - 1) / 2)

    def grid(self, space: vx.Space, device: torch.device | None = None) -> torch.Tensor:
        """
        Coordinates of every voxel of the acquisition grid in a coordinate space.

        Args:
            space (Space): Coordinate space of the points: 'voxel', 'world', or the
                flipped [-1, 1] 'local' space used by torch grid sampling.
            device (device, optional): Device of the grid. Defaults to the geometry's.

        Returns:
            Tensor: Float coordinates of shape $(W, H, D, 3)$.
        """
        space = vx.Space(space)
        device = self.device if device is None else device
        if space == 'local':
            return vx.volume.volume_grid(self.baseshape, localshape=self.baseshape, device=device)
        grid = vx.volume.volume_grid(self.baseshape, device=device)
        return self.map(grid) if space == 'world' else grid

    def local_coordinate_transform(self,
        space: vx.Space = 'voxel',
        dtype: torch.dtype = torch.float32) -> vx.AffineMatrix:
        """
        Build the affine transform mapping coordinates in `space` to the flipped
        [-1, 1] local coordinates used by torch grid sampling, fused into a
        single matrix so repeated conversions cost one matmul-add pass.

        Args:
            space (Space, optional): Source coordinate space of the transform.
            dtype (dtype, optional): Data type of the constructed matrix.

        Returns:
            AffineMatrix: The space-to-local coordinate transform.
        """
        space = vx.Space(space)
        matrix = torch.eye(4, dtype=dtype, device=self.device)
        if space == 'local':
            return vx.AffineMatrix(matrix, dtype=dtype)
        shape = torch.tensor(self.baseshape, dtype=dtype, device=self.device)
        scale = 2 / shape
        if space == 'world':
            inverse = torch.inverse(self.tensor.to(dtype))
            matrix[:3, :3] = (scale.unsqueeze(1) * inverse[:3, :3]).flip(0)
            matrix[:3, 3] = (scale * inverse[:3, 3] + 1 / shape - 1).flip(0)
        else:
            matrix[:3, :3] = torch.diag(scale).flip(0)
            matrix[:3, 3] = (1 / shape - 1).flip(0)
        return vx.AffineMatrix(matrix, dtype=dtype)

    def voxel_to_local_coordinates(self, coords: torch.Tensor) -> torch.Tensor:
        """
        Transform voxel coordinates to flipped local grid coordinates in the
        range [-1, 1], as used for grid sampling in torch.

        Args:
            coords (Tensor): Voxel coordinates of shape (..., 3).

        Returns:
            Tensor: Transformed local coordinates.
        """
        shape = torch.tensor(self.baseshape).to(coords.device)
        return ((2 * coords + 1) / shape - 1).flip(-1)

    def world_to_voxel_units(self, units: torch.Tensor) -> torch.Tensor:
        """
        Convert world units to voxel units.

        Args:
            units (Tensor): Units of size $(1,)$ or $(3,)$ or $(3, 2)$ in world space.

        Returns:
            Tensor: Units in voxel space.
        """
        units = torch.as_tensor(units, device=self.device).float()
        if units.ndim == 0:
            units = units.repeat(3)
        spacing = self.spacing.unsqueeze(1) if units.ndim == 2 else self.spacing
        return units[self.orientation.dims] / spacing

    def voxel_to_world_units(self, units: torch.Tensor) -> torch.Tensor:
        """
        Convert voxel units to world units.

        Args:
            units (Tensor): Units of size $(1,)$ or $(3,)$ or $(3, 2)$ in voxel space.

        Returns:
            Tensor: Units in world space.
        """
        return (self.spacing * units)[self.orientation.dims.argsort()]

    def conform_units(self,
        units: torch.Tensor,
        source: vx.Space,
        target: vx.Space,
        num: int | None = None) -> torch.Tensor:
        """
        Conform units to a target space, e.g. if the input space is 'world', the units are
        converted to world space. Scalars are repeated to length 3.

        Args:
            units (Tensor): Units of size $(1,)$ or $(3,)$ or $(3, N)$
            source (Space): Space of the input units.
            target (Space): Space to convert the units to.
            num (int, optional): Number of units $N$ represented in the second dimension
                of the output tensor. If None, the output tensor will have shape $(3,)$.
        
        Returns:
            Tensor: Units of size $(3, N)$ or $(3,)$ in target space.
        """
        units = torch.as_tensor(units, device=self.device).float()

        if vx.Space(source) == 'world' and vx.Space(target) == 'voxel':
            units = self.world_to_voxel_units(units)
        elif vx.Space(source) == 'voxel' and vx.Space(target) == 'world':
            units = self.voxel_to_world_units(units)

        return vx.slicing.conform_coordinates(units, num)

    def shift(self,
        delta: float | torch.Tensor,
        *components: float,
        space: vx.Space = None) -> VolumeGeometry:
        """
        Shift, or translate, the acquisition geometry.

        Args:
            delta (Tensor): The translation vector of length 3.
            *components (float): Additional components of `delta`, allowing values to
                be passed as separate positional arguments, e.g. `shift(1, 0, 0, 'voxel')`.
            space (Space): The space in which to apply the shift. Can be provided
                as the last positional argument.

        Returns:
            VolumeGeometry: The shifted geometry.
        """
        components, space = vx.arguments.extract_space(components, space)
        delta = vx.arguments.merge_components(delta, components)
        trf = vx.affine.translation_matrix(torch.as_tensor(delta, device=self.device))
        matrix = trf @ self if vx.Space(space) =='world' else self @ trf
        return self._from_new_properties(matrix=matrix)
    
    def shift_to_point(self, target: torch.Tensor, center: bool = True) -> VolumeGeometry:
        """
        Shift the geometry so that the center or origin maps to a target world coordinate.

        Args:
            target (Tensor): Target coordinate to shift to.
            center (bool): If True, shift the center to the target point. Otherwise,
                shift the origin to the target.

        Returns:
            VolumeGeometry: The shifted geometry.
        """
        target = torch.as_tensor(target, device=self.device)
        current = self.center if center else self.origin
        return self.shift(target - current, space='world')

    def scale(self,
        factor: float | torch.Tensor,
        *components: float,
        space: vx.Space = None) -> VolumeGeometry:
        """
        Scale the acquisition geometry.

        Args:
            factor (float or torch.Tensor): The scaling factor.
            *components (float): Additional components of `factor`, allowing values to
                be passed as separate positional arguments, e.g. `scale(1, 1, 2, 'voxel')`.
            space (Space): The space in which to apply the scale. Can be provided
                as the last positional argument.

        Returns:
            VolumeGeometry: The scaled geometry.
        """
        components, space = vx.arguments.extract_space(components, space)
        factor = vx.arguments.merge_components(factor, components)
        diag = torch.ones(4, device=self.device)
        diag[:3] = torch.as_tensor(factor, device=self.device)
        trf = torch.diag(diag)
        matrix = trf @ self.tensor if vx.Space(space) =='world' else self.tensor @ trf
        return self._from_new_properties(matrix=matrix)

    def rotate(self,
        rotation: torch.Tensor,
        *components: float,
        space: vx.Space = None,
        corner: bool = False,
        degrees: bool = True) -> VolumeGeometry:
        """
        Rotate the acquisition geometry.

        Args:
            rotation (Tensor): Rotation angles (x, y, z). If `degrees` is True, the
                angles are in degrees, otherwise they are in radians.
            *components (float): Additional components of `rotation`, allowing angles to
                be passed as separate positional arguments, e.g. `rotate(0, 0, 45, 'world')`.
            space (Space): The space in which to apply the rotation. Can be provided
                as the last positional argument.
            corner (bool, optional): Whether to rotate around the image corner or center. Only
                applicable when the space is 'voxel'. Defaults to True.
            degrees (bool, optional): Whether the angles are defined as degrees or,
                alternatively, as radians.

        Returns:
            VolumeGeometry: The rotated geometry.
        """
        components, space = vx.arguments.extract_space(components, space)
        rotation = vx.arguments.merge_components(rotation, components)
        rotation = torch.as_tensor(rotation, device=self.device)
        trf = vx.affine.angles_to_rotation_matrix(rotation, degrees=degrees)

        if vx.Space(space) == 'world':
            matrix = trf @ self
        elif not corner:
            center = (torch.tensor(self.baseshape, device=self.device) - 1) / 2
            trf = vx.affine.translation_matrix(center) @ trf @ vx.affine.translation_matrix(-center)
            matrix = self @ trf
        else:
            matrix = self @ trf

        return self._from_new_properties(matrix=matrix)

    def shear(
        self,
        shear: torch.Tensor,
        *components: float,
        space: vx.Space = None,
        corner: bool = False) -> VolumeGeometry:
        """
        Shear (skew) the acquisition geometry.

        Args:
            shear (Tensor): Shear factors of shape (3, 2).
            *components (float): Additional components of `shear`, allowing the six
                flattened factors to be passed as separate positional arguments.
            space (Space): The space in which to apply the shear. Can be provided
                as the last positional argument.
            corner (bool, optional): Whether to shear around the image corner or center.
                Only applicable when the space is 'voxel'. Defaults to False.

        Returns:
            VolumeGeometry: The sheared geometry.
        """
        components, space = vx.arguments.extract_space(components, space)
        shear = vx.arguments.merge_components(shear, components)
        shear = torch.as_tensor(shear, device=self.device)
        if shear.numel() != 6:
            raise ValueError('shear must have shape (3, 2) or contain 6 shear factors')

        xy, xz, yx, yz, zx, zy = shear.flatten()

        zero = torch.tensor(0, device=shear.device)
        one  = torch.tensor(1, device=shear.device)

        trf = torch.stack([
            one,  xy,   xz,   zero,
            yx,   one,  yz,   zero,
            zx,   zy,   one,  zero,
            zero, zero, zero, one]).view(4, 4)

        if vx.Space(space) == 'world':
            matrix = trf @ self.tensor
        elif not corner:
            center = (torch.tensor(self.baseshape, device=self.device) - 1) / 2
            trf = (
                vx.affine.translation_matrix(center)
                @ trf
                @ vx.affine.translation_matrix(-center)
            )
            matrix = self.tensor @ trf
        else:
            matrix = self.tensor @ trf

        return self._from_new_properties(matrix=matrix)

    def reorient(self, target: vx.Orientation) -> VolumeGeometry:
        """
        Reorient the acquisition geometry to a new anatomical voxel orientation.

        Args:
            target (Orientation): Target orientation to reorient to.
        
        Returns:
            VolumeGeometry: Reoriented geometry.
        """
        source = self.orientation
        target = cast_orientation(target)

        perm = source.dims.argsort()[target.dims]
        flip = source.flip * target.flip[perm.argsort()]

        baseshape = torch.tensor(self.baseshape)

        trf = vx.AffineMatrix(torch.diag(flip)[:, perm])
        trf[:3, -1] = (baseshape - 1) * (flip < 0)

        slice_direction = None
        if self.slice_direction_is_explicit:
            slice_direction = perm.argsort()[self.slice_direction]

        return VolumeGeometry(baseshape[perm], self @ trf.to(self.device), slice_direction=slice_direction)

    def resample(self,
        spacing: float | torch.Tensor = None,
        *components: float,
        in_plane_spacing: float | torch.Tensor = None,
        slice_spacing: float | torch.Tensor = None) -> VolumeGeometry:
        """
        Resample to a new voxel grid spacing.

        Args:
            spacing (float | Tensor): Target voxel spacing. An isotropic target
                is assumed if a scalar is provided.
            *components (float): Additional components of `spacing`, allowing values to
                be passed as separate positional arguments, e.g. `resample(1, 1, 2)`.
            in_plane_spacing (float | Tensor): Target in-plane voxel spacing. Mutually
                exclusive with the `spacing` argument.
            slice_spacing (float | Tensor): Target slice spacing. Mutually exclusive
                with the `spacing` argument.

        Returns:
            VolumeGeometry: Resampled geometry.
        """
        spacing = vx.arguments.merge_components(spacing, components)
        if spacing is None and in_plane_spacing is None and slice_spacing is None:
            raise ValueError('must set target spacing, in_plane_spacing, or slice_spacing')
        if spacing is not None:
            if in_plane_spacing is not None or slice_spacing is not None:
                raise ValueError('cannot set spacing and in_plane_spacing, slice_spacing')
        else:
            spacing = self.spacing.clone()
            if in_plane_spacing is not None:
                spacing[self.in_plane_directions] = in_plane_spacing
            if slice_spacing is not None:
                spacing[self.slice_direction] = slice_spacing

        if not torch.is_tensor(spacing):
            spacing = torch.tensor(spacing, dtype=torch.float32)
        if spacing.ndim == 0:
            spacing = spacing.repeat(3)
        if spacing.ndim != 1 or spacing.shape[0] != 3:
            raise ValueError(f'expected 3D spacing, got {spacing.ndim}D')

        # compute new shapes and lengths of the new grid (we'll round up here to avoid losing any signal)
        spacing = spacing.to(self.device)
        curshape = torch.tensor(self.baseshape, dtype=torch.float32, device=spacing.device)
        newshape = (self.spacing * curshape / spacing).ceil().int()

        # determine the new geometry
        scale = spacing / self.spacing
        shift = 0.5 * scale * (1 - newshape / curshape)
        matrix = self.shift(shift, space='voxel').scale(scale, space='voxel')

        # we should only transfer an explicit slice direction if the new spacing was
        # designated directly by a target in-plane and/or slice spacing
        slice_direction = None
        if self.slice_direction_is_explicit and (in_plane_spacing is not None or slice_spacing is not None):
            slice_direction = self.slice_direction

        return vx.VolumeGeometry(newshape, matrix, slice_direction=slice_direction)

    def pool(self,
        scale: int = 2,
        *components: int,
        space: vx.Space = None,
        spacing_ratio_thresh: float | None = None) -> VolumeGeometry:
        """
        Pool the geometry with a sliding window.

        By default, this will pool over all dimensions, but it can be conditionally
        disabled for the slice dimension based on the ratio of slice vs in-plane spacing, 
        i.e. the value of `geometry.spacing_ratio`. For example, if the slice spacing is
        `spacing_ratio_thresh` times greater than the in-plane spacing, the slice dimension
        will not be pooled. Mind that if the resulting pooled volume has a slice spacing
        less than the in-plane spacing, it will be resampled to an isotropic resolution.

        There is no analogous `unpool` method because there is complexity in determining
        the desired unpooling strategy. To return to the original geometry, instead use
        the `resample_like` method. If no reference geometry is available, just use
        the `reshape` method to upsample.

        Note that this implementation must mirror the pooling operation used by the volume
        class. Any changes to the pooling operation in one class must be reflected in the other.

        Args:
            scale (int, optional): The size of the pooling window. Defaults to 2.
            *components (int): Additional components of `scale`, allowing values to
                be passed as separate positional arguments, e.g. `pool(2, 2, 1)`.
            space (Space, optional): Space of the scale value. Can be provided as
                the last positional argument. Defaults to 'voxel'.
            spacing_ratio_thresh (float, optional): Slice spacing ratio that determines
                whether the slice dimension is pooled. This is disabled by default.

        Returns:
            VolumeGeometry: Pooled geometry.
        """
        components, space = vx.arguments.extract_space(components, space, default='voxel')
        scale = vx.arguments.merge_components(scale, components)
        scale = self.conform_units(scale, space, 'voxel').round().int().clamp(min=1)

        factors = [min(d, int(s.item())) for s, d in zip(scale, self.baseshape)]

        # check if we should pool the slice dimension based on the spacing ratio threshold
        slice_dim_pooling = spacing_ratio_thresh is None or self.spacing_ratio < spacing_ratio_thresh

        if not slice_dim_pooling:
            factors[self.slice_direction] = 1

        pooled_shape = [math.ceil(s / f) for s, f in zip(self.baseshape, factors)]

        # adjust the geometry based on the pooling factors
        shift = [0.5 * (f - 1) for f in factors]
        adjusted = self.shift(shift, space='voxel').scale(factors, space='voxel')
        pooled = vx.VolumeGeometry(pooled_shape, adjusted)

        # if the slice dimension was not pooled and the resulting slice spacing
        # is less than the in-plane spacing, we need to resample the slice dimension
        if not slice_dim_pooling and self.spacing_ratio < scale[self.slice_direction]:
            spacing = pooled.spacing.clone()
            spacing[self.slice_direction] = spacing[self.in_plane_directions].mean()
            pooled = pooled.resample(spacing)

        # sanity check
        if pooled.spacing_ratio < 0.99:
            raise ValueError('unexpected spacing ratio after pooling operation')

        return pooled

    def reshape(self,
        baseshape: int | torch.Size,
        *components: int,
        from_origin: bool = False,
        stretch: bool = False) -> VolumeGeometry:
        """
        Modify the spatial extent of the volume geometry, cropping or padding around the
        center image to fit a given **baseshape**.

        This method is symmetric in that performing a reverse reshape operation
        will always yield the original geometry.

        Args:
            baseshape (int | Size): Target spatial (3D) shape. An isotropic shape
                is assumed if a scalar is provided.
            *components (int): Additional components of `baseshape`, allowing values to
                be passed as separate positional arguments, e.g. `reshape(64, 64, 64)`.
            from_origin (bool, optional): If True, padding or cropping will be done
                at the ends of the image shape and not centered.
            stretch (bool, optional): If True, the grid is stretched (or squashed) to
                the target shape instead of cropped or padded, i.e. the world-space
                extent is preserved and the voxel spacing is rescaled along each axis.
                Cannot be combined with `from_origin`.

        Returns:
            VolumeGeometry: Reshaped geometry.
        """
        baseshape = vx.arguments.merge_components(baseshape, components)
        if isinstance(baseshape, int):
            baseshape = (baseshape,) * 3
        baseshape = torch.Size(baseshape)
        if baseshape == self.baseshape:
            return self

        if stretch:
            if from_origin:
                raise ValueError('cannot set both stretch and from_origin')
            # the new voxel size in units of the old grid, with a half-voxel shift
            # so the outer voxel edges (not the centers) remain fixed
            factor = torch.tensor(self.baseshape, dtype=torch.float32, device=self.device) / \
                     torch.tensor(baseshape, dtype=torch.float32, device=self.device)
            matrix = self.shift(0.5 * (factor - 1), space='voxel').scale(factor, space='voxel')
            return self._from_new_properties(baseshape=baseshape, matrix=matrix.tensor)

        if from_origin:
            return self._from_new_properties(baseshape=baseshape, keep_reference=True)

        shift = (torch.tensor(self.baseshape) - torch.tensor(baseshape)) // 2
        return self.shift(shift, space='voxel').reshape(baseshape, from_origin=True)

    def pad(self,
        margin: float | torch.Tensor,
        *components: float,
        space: vx.Space = None) -> VolumeGeometry:
        """
        Pad the spatial extent of the volume geometry by a given margin. Note that
        a negative margin value will result in trimming (cropping).

        Args:
            margin (float or Tensor): Delta of specified units to pad (or crop)
                the volume by in each direction. Can be of size $(1,)$, $(3,)$,
                or $(3, 2)$.
            *components (float): Additional components of `margin`, allowing values to
                be passed as separate positional arguments, e.g. `pad(1, 2, 3, 'voxel')`.
            space (Space): The space of the margin, either 'voxel' or 'world'. Can be
                provided as the last positional argument.

        Returns:
            VolumeGeometry: Reshaped volume geometry.
        """
        components, space = vx.arguments.extract_space(components, space)
        margin = vx.arguments.merge_components(margin, components)
        margin = self.conform_units(margin, space, 'voxel', 2).cpu().round().int()
        new_shape = torch.tensor(self.baseshape) + margin.sum(-1)
        return self.shift(-margin[:, 0], space='voxel').reshape(new_shape, from_origin=True)

    def trim(self,
        margin: float | torch.Tensor,
        *components: float,
        space: vx.Space = None) -> VolumeGeometry:
        """
        Trim the spatial extent of the volume geometry by a given margin. This is
        equivalent to padding with negative margin values.

        Args:
            margin (float or Tensor): Delta of specified units to trim the volume
                by in each direction. Can be of size $(1,)$, $(3,)$, or $(3, 2)$.
            *components (float): Additional components of `margin`, allowing values to
                be passed as separate positional arguments, e.g. `trim(1, 2, 3, 'voxel')`.
            space (Space): The space of the margin, either 'voxel' or 'world'. Can be
                provided as the last positional argument.

        Returns:
            VolumeGeometry: Reshaped volume geometry.
        """
        components, space = vx.arguments.extract_space(components, space)
        margin = vx.arguments.merge_components(margin, components)
        return self.pad(-torch.as_tensor(margin), space=space)

    def bounds(self,
        margin: float | torch.Tensor = None,
        *components: float,
        space: vx.Space = None) -> vx.BoundingBox:
        """
        Compute a world-space bounding box enclosing the grid. The box covers
        the full extent of the voxels, i.e. it is padded 0.5 voxels beyond the
        outermost voxel centers on every side.

        Args:
            margin (float or Tensor, optional): Margin to expand the bounds.
                Can be a positive or negative delta.
            *components (float): Additional components of `margin`, allowing values to
                be passed as separate positional arguments, e.g. `bounds(1, 2, 3)`.
            space (Space, optional): Space of the margin values, either 'voxel' or 'world'.
                Can be provided as the last positional argument. Defaults to 'world'.

        Returns:
            BoundingBox: Bounding box in world-space coordinates.
        """
        components, space = vx.arguments.extract_space(components, space, default='world')
        margin = vx.arguments.merge_components(margin, components)
        shape = torch.tensor(self.baseshape, device=self.device).float()
        box = vx.BoundingBox.from_min_max(torch.full_like(shape, -0.5), shape - 0.5)

        # expand (or shrink) margin around border
        if margin is not None:
            box = box.pad(self.conform_units(margin, space, 'voxel', 2))

        # move the voxel-space box into world coordinates
        return box.transform(self)

    def _bounds_voxel_range(self,
        bounds: vx.BoundingBox,
        margin: float | torch.Tensor = None,
        space: vx.Space = 'world',
        clamp: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute the inclusive integer voxel-coordinate range [minc, maxc] spanning
        the voxel centers contained in a world-space bounding box.

        Args:
            bounds (BoundingBox): Bounding box in world-space coordinates.
            margin (float or Tensor, optional): Margin to expand the range.
                Can be a positive or negative delta.
            space (Space, optional): Space of the margin values, either 'voxel' or 'world'.
            clamp (bool, optional): Whether to clamp the range to the grid extent,
                raising an error if the box does not intersect the grid.

        Returns:
            tuple of Tensor: Minimum and maximum voxel coordinates.
        """
        if not isinstance(bounds, vx.BoundingBox):
            raise TypeError(f'bounds must be a BoundingBox, got {type(bounds).__name__}')
        points = self.inverse().map(bounds.corner_points().detach())

        # keep only voxel centers inside the box
        minc = points.amin(0).ceil().int()
        maxc = points.amax(0).floor().int()

        if margin is not None:
            margin = self.conform_units(margin, space, 'voxel', 2).round().int()
            minc -= margin[:, 0]
            maxc += margin[:, 1]

        if clamp:
            shape = torch.tensor(self.baseshape, device=minc.device)
            minc = minc.clamp(min=0)
            maxc = maxc.clamp(max=shape - 1)
            if (minc > maxc).any():
                raise ValueError('bounding box does not intersect the grid extent')

        return minc, maxc

    def crop(self,
        bounds: vx.BoundingBox,
        margin: float | torch.Tensor = None,
        space: vx.Space = 'world') -> VolumeGeometry:
        """
        Crop the geometry grid to the voxel centers contained in a world-space
        bounding box, clamped to the current grid extent. Use `fit_to_bounds` to
        instead refit the grid without clamping.

        Args:
            bounds (BoundingBox): Bounding box to crop to.
            margin (float or Tensor, optional): Margin to expand the cropping boundary.
                Can be a positive or negative delta. The boundary will be clipped if
                it extends beyond the shape of the grid.
            space (Space, optional): Space of the margin values, either 'voxel' or 'world'.

        Returns:
            VolumeGeometry: Cropped geometry.
        """
        minc, maxc = self._bounds_voxel_range(bounds, margin, space, clamp=True)
        return self.shift(minc, 'voxel').reshape(maxc - minc + 1, from_origin=True)

    def fit_to_bounds(self,
        bounds: vx.BoundingBox,
        margin: float | torch.Tensor = None,
        space: vx.Space = 'world') -> VolumeGeometry:
        """
        Reposition and reshape the geometry grid to capture the voxel centers
        contained in a world-space bounding box. Unlike `crop`, the grid is not
        clamped to the current extent and may grow beyond it.

        Args:
            bounds (BoundingBox): Bounding box to fit to.
            margin (float or Tensor, optional): Margin to expand the bounding box
                around the bounds. Can be a positive or negative delta.
            space (Space, optional): Space of the margin values, either 'voxel' or 'world'.

        Returns:
            VolumeGeometry: Reshaped geometry.
        """
        minc, maxc = self._bounds_voxel_range(bounds, margin, space)
        return self.shift(minc, 'voxel').reshape(maxc - minc + 1, from_origin=True)

    def zeros_like(self,
        channels: int = 1,
        dtype: torch.dtype | None = None) -> vx.Volume:
        """
        Create a volume of zeros.

        Args:
            channels (int, optional): Number of channels for the new volume.
            dtype (torch.dtype, optional): Target data type.

        Returns:
            Volume: A new volume instance filled with zeros.
        """
        shape = (channels, *self.baseshape)
        return vx.Volume(torch.zeros(shape, dtype=dtype, device=self.device), self)

    def ones_like(self,
        channels: int = 1,
        dtype: torch.dtype | None = None) -> vx.Volume:
        """
        Create a volume of ones.

        Args:
            channels (int, optional): Number of channels for the new volume.
            dtype (torch.dtype, optional): Target data type.

        Returns:
            Volume: A new volume instance filled with ones.
        """
        shape = (channels, *self.baseshape)
        return vx.Volume(torch.ones(shape, dtype=dtype, device=self.device), self)

    def full_like(self,
        fill: float,
        channels: int = 1,
        dtype: torch.dtype | None = None) -> vx.Volume:
        """
        Create a volume filled with a specific value.

        Args:
            fill (float): The fill value.
            channels (int, optional): Number of channels for the new volume.
            dtype (torch.dtype, optional): Target data type.

        Returns:
            Volume: A new filled volume instance.
        """
        shape = (channels, *self.baseshape)
        return vx.Volume(torch.full(shape, fill, dtype=dtype, device=self.device), self)

    def rand_like(self,
        channels: int = 1,
        dtype: torch.dtype | None = None) -> vx.Volume:
        """
        Create a volume of random values. Values are sampled from a uniform
        distribution on the interval [0, 1).

        Args:
            channels (int, optional): Number of channels for the new volume.
            dtype (torch.dtype, optional): Target data type.

        Returns:
            Volume: A new random volume instance.
        """
        shape = (channels, *self.baseshape)
        return vx.Volume(torch.rand(shape, dtype=dtype, device=self.device), self)

    def randn_like(self,
        channels: int = 1,
        dtype: torch.dtype | None = None) -> vx.Volume:
        """
        Create a volume of random values. Values are sampled from a normal
        distribution with mean 0 and variance 1.

        Args:
            channels (int, optional): Number of channels for the new volume.
            dtype (torch.dtype, optional): Target data type.

        Returns:
            Volume: A new random volume instance.
        """
        shape = (channels, *self.baseshape)
        return vx.Volume(torch.randn(shape, dtype=dtype, device=self.device), self)


class AcquisitionGeometry(VolumeGeometry):
    """
    Deprecated alias of `VolumeGeometry`.
    """

    def __init__(self, *args, **kwargs) -> None:
        warnings.warn('AcquisitionGeometry is deprecated, use VolumeGeometry instead',
                      FutureWarning, stacklevel=2)
        super().__init__(*args, **kwargs)


class SliceStackGeometry:
    """
    Geometry representing the linear relationship between the slice coordinates
    of a slice stack and a three-dimensional world space. Every slice carries
    its own matrix, so the slices need not form a uniform grid.
    """

    def __init__(self,
        baseshape: torch.Size,
        matrices: torch.Tensor | None = None,
        device: torch.device | None = None) -> None:
        """
        Args:
            baseshape (Size): The $(N, X, Y)$ shape of the slice stack.
            matrices (Tensor, optional): Slice-to-world matrices of shape $(N, 4, 4)$.
                Each is the voxel-to-world transform of a slice as a single-slice
                volume, with the third column spanning the slice thickness. If None,
                the slices form a unit-spaced stack centered at the world origin.
            device (device, optional): Device to store the matrices on.
        """
        vx.caching.init_property_cache(self)

        baseshape = torch.Size(baseshape)
        if matrices is None:
            center = (torch.tensor(baseshape, device=device) - 1) / 2
            matrices = torch.eye(4, device=device).repeat(baseshape[0], 1, 1)
            matrices[:, :2, 3] = -center[1:]
            matrices[:, 2, 3] = torch.arange(baseshape[0], device=device) - center[0]
        matrices = torch.as_tensor(matrices, device=device).float()
        if matrices.shape != (baseshape[0], 4, 4):
            raise ValueError(f'expected slice matrices of shape {(baseshape[0], 4, 4)}, '
                             f'got {tuple(matrices.shape)}')
        self._baseshape = baseshape
        self._tensor = matrices

    @property
    def tensor(self) -> torch.Tensor:
        """
        Slice-to-world matrices of shape $(N, 4, 4)$.
        """
        return self._tensor

    @property
    def device(self) -> torch.device:
        """
        Device of the matrix tensor.
        """
        return self.tensor.device

    @property
    def baseshape(self) -> torch.Size:
        """
        The $(N, X, Y)$ shape of the slice stack.
        """
        return self._baseshape

    @property
    def num_slices(self) -> int:
        """
        The number of slices.
        """
        return self.baseshape[0]

    @vx.caching.cached
    def normals(self) -> torch.Tensor:
        """
        Unit normals of the slice planes, of shape $(N, 3)$, pointing along
        the slice thickness.
        """
        normals = torch.linalg.cross(self.tensor[:, :3, 0], self.tensor[:, :3, 1])
        normals = normals * (normals * self.tensor[:, :3, 2]).sum(-1, keepdim=True).sign()
        return torch.nn.functional.normalize(normals, dim=-1)

    @vx.caching.cached
    def thickness(self) -> torch.Tensor:
        """
        Thickness of each slice along its normal, of shape $(N,)$.
        """
        return (self.normals * self.tensor[:, :3, 2]).sum(-1)

    @vx.caching.cached
    def centers(self) -> torch.Tensor:
        """
        World coordinates of the slice centers, of shape $(N, 3)$.
        """
        center = (torch.tensor(self.baseshape[1:], device=self.device) - 1) / 2
        return self.tensor[:, :3, :2] @ center + self.tensor[:, :3, 3]

    def detach(self) -> SliceStackGeometry:
        """
        Detach the matrix tensor from the current computational graph.
        """
        return SliceStackGeometry(self.baseshape, self.tensor.detach())

    def to(self, device: torch.device) -> SliceStackGeometry:
        """
        Move the matrix tensor to a device.
        """
        return SliceStackGeometry(self.baseshape, self.tensor.to(device))

    def cuda(self) -> SliceStackGeometry:
        """
        Move the matrix tensor to the GPU.
        """
        return SliceStackGeometry(self.baseshape, self.tensor.cuda())

    def cpu(self) -> SliceStackGeometry:
        """
        Move the matrix tensor to the CPU.
        """
        return SliceStackGeometry(self.baseshape, self.tensor.cpu())

    def transform(self, affine: vx.AffineMatrix) -> SliceStackGeometry:
        """
        Apply a world-space affine transform to every slice.

        Args:
            affine (AffineMatrix): Transform to apply.

        Returns:
            SliceStackGeometry: The transformed geometry.
        """
        matrix = vx.AffineMatrix(affine).tensor.to(self.device)
        return SliceStackGeometry(self.baseshape, matrix @ self.tensor)

    @vx.caching.cached
    def step(self) -> torch.Tensor:
        """
        Mean step between the origins of neighboring slices, of shape $(3,)$.
        For a single slice, this is its thickness vector.
        """
        if self.num_slices == 1:
            return self.tensor[0, :3, 2]
        return (self.tensor[-1, :3, 3] - self.tensor[0, :3, 3]) / (self.num_slices - 1)

    def is_uniform(self, tol: float = 1e-4) -> bool:
        """
        Determine if the slices form a regular grid in order, sharing their in-plane
        axes with evenly spaced origins. Such a slice stack is equivalent to a volume
        with `step` as its slice axis, whatever the slice thickness.

        Args:
            tol (float, optional): Absolute tolerance of the matrix comparison.

        Returns:
            bool: True if the slices form a regular grid.
        """
        steps = torch.arange(self.num_slices, device=self.device).unsqueeze(1)
        origins = self.tensor[0, :3, 3] + steps * self.step
        return bool(self.step.norm() > tol) and \
            self.tensor[:, :3, :2].allclose(self.tensor[0, :3, :2], atol=tol, rtol=0) and \
            self.tensor[:, :3, 3].allclose(origins, atol=tol, rtol=0)

    def blocks(self,
        angle: float | None = 1.0,
        gap: float | None = 2.0,
        coverage: bool = True) -> list[torch.Tensor]:
        """
        Group the slices into uniform blocks that can each be treated as a volume.
        A block holds slices on parallel planes with no large gap between neighbors.
        Slices are grouped regardless of their order in the slice stack.

        Args:
            angle (float, optional): Maximum angle in degrees between the normal of
                a slice and the normal of the first slice of its block. If None,
                slices of any orientation are grouped.
            gap (float, optional): A block is cut between neighboring slices whose
                distance exceeds `1 + gap` times a reference length. If None,
                blocks are never cut.
            coverage (bool, optional): If True, the reference length is the slice
                thickness, so `gap` measures the space left uncovered between slices
                in units of thickness. Otherwise it is the median slice distance.

        Returns:
            list of Tensor: Slice indices of each block, sorted by position along
                the block normal.
        """
        blocks = []
        remaining = torch.arange(self.num_slices, device=self.device)
        while len(remaining) > 0:

            # gather the slices parallel to the first remaining one
            normal = self.normals[remaining[0]]
            parallel = torch.ones_like(remaining, dtype=torch.bool)
            if angle is not None:
                parallel = self.normals[remaining] @ normal >= math.cos(math.radians(angle)) - 1e-6
            group, remaining = remaining[parallel], remaining[~parallel]

            # sort along the normal
            position, order = (self.centers[group] @ normal).sort()
            group = group[order]
            distance = position.diff()
            if (distance < 1e-4).any():
                raise ValueError('cannot group a slice stack with multiple slices at the same position')

            # cut wherever neighboring slices are too far apart
            cuts = []
            if gap is not None and len(distance) > 0:
                reference = distance.median()
                if coverage:
                    thickness = self.thickness[group]
                    reference = (thickness[:-1] + thickness[1:]) / 2
                cuts = ((distance > (1 + gap) * reference).nonzero().flatten() + 1).tolist()
            blocks.extend(group.tensor_split(cuts))

        return blocks

    def as_volume(self,
        spacing: str | float = 'min',
        preserve_tilt: bool = False,
        angle: float | None = 1.0,
        gap: float | None = 2.0,
        coverage: bool = True) -> VolumeGeometry:
        """
        Compute a volume geometry that covers the slice stack. The grid is aligned with
        the largest block of slices (see `blocks`) and fit to the pixel centers of
        every slice.

        Args:
            spacing (str or float, optional): Slice spacing of the grid, either a
                value or the 'min', 'median', or 'max' slice distance of the block.
            preserve_tilt (bool, optional): If True, the slice axis of the grid
                follows the slice origins of the block instead of its normal, so
                a tilted block is kept as a sheared grid.
            angle (float, optional): Maximum normal angle within a block.
            gap (float, optional): Maximum relative gap within a block.
            coverage (bool, optional): Whether the gap is relative to slice thickness.

        Returns:
            VolumeGeometry: Geometry of baseshape $(X, Y, N)$.
        """
        block = max(self.blocks(angle, gap, coverage), key=len)
        normal = self.normals[block[0]]

        if isinstance(spacing, str):
            if spacing not in ('min', 'median', 'max'):
                raise ValueError(f'unknown slice spacing \'{spacing}\'')
            distance = (self.centers[block] @ normal).diff().abs()
            spacing = getattr(distance, spacing)() if len(distance) > 0 else self.thickness[block[0]]

        # step along the normal, or along the slice origins of a tilted block
        axis = normal
        if preserve_tilt and len(block) > 1:
            axis = self.tensor[block[-1], :3, 3] - self.tensor[block[0], :3, 3]
            axis = axis / (axis @ normal)

        # align the grid with the first slice of the block
        grid = self.tensor[block[0]].clone()
        grid[:3, 2] = axis * spacing
        grid = vx.AffineMatrix(grid)

        # fit the extent to the corner pixel centers of every slice
        x, y = self.baseshape[1] - 1, self.baseshape[2] - 1
        corners = torch.tensor([[0, 0, 0], [x, 0, 0], [0, y, 0], [x, y, 0]], device=self.device).float()
        points = corners @ self.tensor[:, :3, :3].transpose(1, 2) + self.tensor[:, None, :3, 3]
        coords = grid.inverse().map(points.view(-1, 3))
        minc = coords.amin(0)
        baseshape = (coords.amax(0) - minc - 1e-4).ceil().int() + 1

        matrix = grid @ vx.affine.translation_matrix(minc)
        return VolumeGeometry(baseshape, matrix, slice_direction=2)

    def zeros_like(self,
        channels: int = 1,
        dtype: torch.dtype | None = None) -> vx.SliceStack:
        """
        Create a slice stack of zeros.

        Args:
            channels (int, optional): Number of channels for the new slice stack.
            dtype (torch.dtype, optional): Target data type.

        Returns:
            SliceStack: A new slice stack instance filled with zeros.
        """
        shape = (channels, *self.baseshape)
        return vx.SliceStack(torch.zeros(shape, dtype=dtype, device=self.device), self)

    def ones_like(self,
        channels: int = 1,
        dtype: torch.dtype | None = None) -> vx.SliceStack:
        """
        Create a slice stack of ones.

        Args:
            channels (int, optional): Number of channels for the new slice stack.
            dtype (torch.dtype, optional): Target data type.

        Returns:
            SliceStack: A new slice stack instance filled with ones.
        """
        shape = (channels, *self.baseshape)
        return vx.SliceStack(torch.ones(shape, dtype=dtype, device=self.device), self)

    def full_like(self,
        fill: float,
        channels: int = 1,
        dtype: torch.dtype | None = None) -> vx.SliceStack:
        """
        Create a slice stack filled with a specific value.

        Args:
            fill (float): The fill value.
            channels (int, optional): Number of channels for the new slice stack.
            dtype (torch.dtype, optional): Target data type.

        Returns:
            SliceStack: A new filled slice stack instance.
        """
        shape = (channels, *self.baseshape)
        return vx.SliceStack(torch.full(shape, fill, dtype=dtype, device=self.device), self)

    def rand_like(self,
        channels: int = 1,
        dtype: torch.dtype | None = None) -> vx.SliceStack:
        """
        Create a slice stack of random values. Values are sampled from a uniform
        distribution on the interval [0, 1).

        Args:
            channels (int, optional): Number of channels for the new slice stack.
            dtype (torch.dtype, optional): Target data type.

        Returns:
            SliceStack: A new random slice stack instance.
        """
        shape = (channels, *self.baseshape)
        return vx.SliceStack(torch.rand(shape, dtype=dtype, device=self.device), self)

    def randn_like(self,
        channels: int = 1,
        dtype: torch.dtype | None = None) -> vx.SliceStack:
        """
        Create a slice stack of random values. Values are sampled from a normal
        distribution with mean 0 and variance 1.

        Args:
            channels (int, optional): Number of channels for the new slice stack.
            dtype (torch.dtype, optional): Target data type.

        Returns:
            SliceStack: A new random slice stack instance.
        """
        shape = (channels, *self.baseshape)
        return vx.SliceStack(torch.randn(shape, dtype=dtype, device=self.device), self)


def cast_volume_geometry(obj) -> VolumeGeometry:
    """
    Cast an object to a VolumeGeometry.

    Args:
        obj (Volume | VolumeGeometry | Warp): Object to cast.

    Returns:
        VolumeGeometry: The cast geometry.
    """
    if isinstance(obj, vx.VolumeGeometry):
        return obj
    elif isinstance(obj, (vx.Volume, vx.Warp)):
        return obj.geometry
    else:
        raise ValueError(f'cannot cast {type(obj)} to VolumeGeometry')


def cast_acquisition_geometry(obj) -> VolumeGeometry:
    """
    Deprecated alias of `cast_volume_geometry`.
    """
    warnings.warn('cast_acquisition_geometry() is deprecated, use cast_volume_geometry() instead',
                  FutureWarning, stacklevel=2)
    return cast_volume_geometry(obj)


class Orientation:
    """
    The anatomical orientation of the voxel coordinate system.

    There are 48 possible orientations of voxel data in a 3D grid. These are
    defined by the permutations and flips of the grid axes relative to a global
    coordinate space. By default, we use a 'RAS' anatomical world coordinate system,
    which is characterized by the following axis directions:
    
        - x axis: left (L) to right (R)
        - y axis: posterior (P) to anterior (A)
        - z axis: inferior (I) to superior (S)

    Thus, orientations are defined by a three-character string, which maps a voxel
    coordinate axis to the corresponding anatomical axis direction in 'RAS' space.
    """

    def __init__(self, item: str | vx.AffineMatrix) -> None:
        """
        Args:
            item (str | AffineMatrix): Orientation string or affine matrix.
        """

        # this defines the axes of the anatomical world space. in the future, this
        # could be a global setting configured changed by the user
        self.axes = 'LRPAIS'

        if isinstance(item, str):
            try:
                indices = [self.axes.index(x) for x in item]
            except:
                raise ValueError(f'orientation string must contain one of {self.axes}')
            self.dims = torch.as_tensor([0, 0, 1, 1, 2, 2])[indices]
            self.flip = torch.as_tensor([-1, 1, -1, 1, -1, 1])[indices]

        elif isinstance(item, vx.AffineMatrix):
            tensor = item[:3, :3].detach().cpu()
            # self.dims = tensor.abs().argmax(1)
            # self.flip = tensor[tensor.abs().argmax(0), [0, 1, 2]].sign().int()
            self.dims = tensor.abs().argmax(0)
            self.flip = tensor[self.dims, [0, 1, 2]].sign().int()

        else:
            raise ValueError(f'cannot create orientation from {type(item)}')

    @property
    def name(self) -> str:
        """
        Abbreviated orientation name.
        """
        indices = self.dims * 2 + (self.flip > 0)
        return ''.join([self.axes[i] for i in indices])

    def __repr__(self) -> str:
        return f"Orientation('{self.name}')"
    
    def __eq__(self, other: Orientation) -> bool:
        other = cast_orientation(other)
        return torch.equal(self.dims, other.dims) and torch.equal(self.flip, other.flip)

    def dim_map(self, target: Orientation) -> torch.Tensor:
        """
        Map dimensions from this orientation to another.

        Args:
            target (Orientation): Target orientation.

        Returns:
            Tensor: 3D integer mapping of dimensions.
        """
        return self.dims.argsort()[cast_orientation(target).dims]

    def view(self, dim: int) -> str:
        """
        Get the name of the view plane (axial, coronal, sagittal) for a given dimension.

        Args:
            dim (int): Dimension index.
        
        Returns:
            str: View plane name.
        """
        views = ['axial', 'coronal', 'sagittal']
        return views[vx.Orientation('SAR').dim_map(self)[dim]]


def cast_orientation(obj: Orientation | str | vx.AffineMatrix) -> Orientation:
    """
    Cast an object to an Orientation instance.

    Args:
        obj (Orientation | str | AffineMatrix): Object to cast.

    Returns:
        Orientation: The cast orientation.
    """
    if isinstance(obj, Orientation):
        return obj
    return Orientation(obj)


def geometry_from_spacing(
    baseshape: torch.Size,
    spacing: float | torch.Tensor,
    orientation: Orientation | str = 'RAS',
    space: vx.Space = 'world',
    device: torch.device | None = None) -> VolumeGeometry:
    """
    Construct an acquisition geometry with a given voxel spacing and anatomical
    orientation, centered at the world origin.

    Args:
        baseshape (Size): The spatial shape (3D dimensions) of the acquisition.
        spacing (float | Tensor): Voxel spacing. An isotropic spacing is assumed
            if a scalar is provided.
        orientation (Orientation | str): Anatomical orientation of the voxel
            coordinate system.
        space (Space): Space of the spacing components. If 'world', components are
            ordered along the world axes and permuted to the corresponding grid
            dimensions. If 'voxel', they map directly to the grid dimensions.
        device (device, optional): Device to store the matrix on. If None, the
            device of the `spacing` tensor is used.

    Returns:
        VolumeGeometry: Constructed geometry.
    """
    if not torch.is_tensor(spacing):
        spacing = torch.tensor(spacing, dtype=torch.float32)
    if spacing.ndim == 0:
        spacing = spacing.repeat(3)
    if spacing.ndim != 1 or spacing.shape[0] != 3:
        raise ValueError(f'expected 3D spacing, got {spacing.ndim}D')

    if device is None:
        device = spacing.device
    else:
        spacing = spacing.to(device)

    orientation = cast_orientation(orientation)
    if vx.Space(space) == 'world':
        spacing = spacing[orientation.dims]

    matrix = torch.zeros(4, 4, device=device)
    matrix[3, 3] = 1
    matrix[orientation.dims, torch.arange(3)] = orientation.flip.to(device) * spacing
    center = (torch.tensor(baseshape, device=device) - 1) / 2
    matrix[:3, -1] = -matrix[:3, :3] @ center

    return VolumeGeometry(baseshape, matrix)


def geometries_equal(
    a: VolumeGeometry,
    b: VolumeGeometry,
    tol: float = 1e-6) -> bool:
    """
    Check if two geometries are equal within a given tolerance.

    Args:
        a (VolumeGeometry): First geometry to compare.
        b (VolumeGeometry): Second geometry to compare.
        tol (float, optional): Tolerance for matrix comparison.

    Returns:
        bool: True if the geometries are equal, False otherwise.
    """
    if a.baseshape != b.baseshape:
        return False
    if not a.tensor.allclose(b.tensor, atol=tol, rtol=0):
        return False
    return True
