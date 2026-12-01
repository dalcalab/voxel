"""
Methods related to a stack of image slices with a world-space geometry.
"""

from __future__ import annotations

import os
import torch
import voxel as vx


class SliceStack(vx.SpatialImage):
    """
    A multi-channel stack of image slices with a world-space representation.

    The slice stack tensor has dimensions $(C, N, X, Y)$ where $C$ is the number of
    feature channels, $N$ is the number of slices, and $X, Y$ are the in-plane
    dimensions. Each slice is positioned independently in world space, so the
    slices need not form a uniform grid.
    """

    def __init__(self,
        tensor: torch.Tensor,
        geometry: vx.SliceStackGeometry | torch.Tensor | None = None,
        labels: vx.LabelLookup | None = None) -> None:
        """
        Args:
            tensor (Tensor): Image data tensor of shape $(C, N, X, Y)$ or $(N, X, Y)$.
            geometry (SliceStackGeometry or Tensor, optional): SliceStack geometry or
                slice-to-world matrices of shape $(N, 4, 4)$. If None, the slices
                form a unit-spaced stack centered at the world origin.
            labels (LabelLookup, optional): A lookup table annotating the integer
                values of a label-mapped slice stack with names and colors.
        """
        super().__init__(tensor, geometry, labels)

    @property
    def geometry(self) -> vx.SliceStackGeometry:
        """
        The slice stack geometry representing the transformation of each slice
        from voxel-center coordinates to world-space (or scanner) coordinates.
        """
        return self._geometry

    @geometry.setter
    def geometry(self, geometry: vx.SliceStackGeometry):
        if not isinstance(geometry, vx.SliceStackGeometry):
            geometry = vx.SliceStackGeometry(self.baseshape, geometry, device=self.device)
        elif geometry.baseshape != self.baseshape:
            raise ValueError(f'slice stack geometry shape {tuple(geometry.baseshape)} must '
                             f'match the image base shape {tuple(self.baseshape)}')
        self._geometry = geometry

    def save(self, filename: os.PathLike, fmt: str | None = None) -> None:
        """
        Save the slice stack to a file.

        Args:
            filename (PathLike): The path to the file to save.
            fmt (str, optional): The format of the file. If None, the format is
                determined by the file extension.
        """
        vx.save_slice_stack(self, filename, fmt=fmt)

    @property
    def num_slices(self) -> int:
        """
        The number of slices (the second slice stack dimension size).
        """
        return self.tensor.shape[1]

    def crop(self, cropping: tuple) -> SliceStack:
        """
        Crop the slice stack with a slicing tuple, which selects slices along the
        slice dimension and crops within the plane.

        Args:
            cropping (tuple): Slices over the $(C, N, X, Y)$ dimensions.

        Returns:
            SliceStack: The cropped slice stack instance.
        """
        if not isinstance(cropping, tuple):
            cropping = (cropping,)
        expanded = vx.slicing.expand_slicing(cropping, 4)
        if any(isinstance(s, int) for s in expanded[1:]):
            raise ValueError('cannot remove a spatial dimension when cropping a slice stack')
        cropped = self.tensor[expanded]

        # shift and scale the in-plane coordinates of the selected slices
        minc, _, stride = vx.slicing.slicing_to_coordinates(expanded[2:], self.baseshape[1:])
        trf = torch.eye(4, device=self.device)
        trf[:2, 3] = minc.to(self.device)
        if stride is not None:
            trf[[0, 1], [0, 1]] = stride.float().to(self.device)
        matrices = self.geometry.tensor[expanded[1]] @ trf
        return self.new(cropped, vx.SliceStackGeometry(cropped.shape[-3:], matrices))

    def transform(self, transform: vx.AffineMatrix) -> SliceStack:
        """
        Apply a world-space affine transform to the slice stack. This only moves the
        slice geometries, never the image data. Deformations are not supported.

        Args:
            transform (AffineMatrix): Transform to apply.

        Returns:
            SliceStack: Transformed slice stack.
        """
        if isinstance(transform, vx.TransformSeries):
            transform = transform.condense()
        if not isinstance(transform, (vx.AffineMatrix, torch.Tensor)):
            raise TypeError(f'cannot transform a slice stack by a {type(transform).__name__}')
        return self.new(self.tensor, self.geometry.transform(transform))

    def split(self,
        angle: float | None = 1.0,
        gap: float | None = 2.0,
        coverage: bool = True) -> list[SliceStack]:
        """
        Split the slice stack into uniform blocks that can each be treated as a volume.
        A block holds slices on parallel planes with no large gap between neighbors,
        sorted by position along the block normal.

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
            list of SliceStack: The slice stack blocks.
        """
        return [self[:, block] for block in self.geometry.blocks(angle, gap, coverage)]

    def sample(self,
        points: torch.Tensor,
        mode: str = 'linear',
        fill: float = 0,
        angle: float | None = 1.0,
        gap: float | None = 2.0,
        coverage: bool = True) -> torch.Tensor:
        """
        Sample slice stack features at a set of world-space points. Each block of
        slices (see `split`) is sampled as a volume, in which the slice coordinate
        of a point follows the positions of the two slices that bracket it. Points
        covered by multiple blocks take the mean across blocks, or the first block
        with nearest sampling.

        Args:
            points (Tensor): World coordinates of shape $(..., 3)$.
            mode (str, optional): The sampling mode, either 'linear' or 'nearest'.
            fill (float, optional): Value of points not covered by any slice.
            angle (float, optional): Maximum normal angle within a block.
            gap (float, optional): Maximum relative gap within a block.
            coverage (bool, optional): Whether the gap is relative to slice thickness.

        Returns:
            Tensor: The sampled features, with shape $(..., C)$.
        """
        geometry = self.geometry
        flat = points.reshape(-1, 3).to(geometry.tensor)
        total = torch.zeros(self.num_channels, len(flat), device=self.device)
        count = torch.zeros(len(flat), device=self.device)

        for block in geometry.blocks(angle, gap, coverage):

            # slice positions along the block normal
            normal = geometry.normals[block[0]]
            position, order = (geometry.centers[block] @ normal).sort()
            block = block[order]
            depth = flat @ normal

            # the slices bracketing each point and the weight between them
            upper = torch.searchsorted(position, depth).clamp(max=len(block) - 1)
            lower = (upper - 1).clamp(min=0)
            span = (position[upper] - position[lower]).clamp(min=1e-6)
            weight = ((depth - position[lower]) / span).clamp(0, 1)
            if mode == 'nearest':
                weight = weight.round()

            # in-plane coordinates, blended between the two slices
            inverse = torch.linalg.inv(geometry.tensor[block])[:, :2]
            rows = torch.lerp(inverse[lower], inverse[upper], weight.view(-1, 1, 1))
            uv = (rows[..., :3] @ flat.unsqueeze(-1)).squeeze(-1) + rows[..., 3]

            # sample the block as a volume at fractional slice coordinates
            tensor = self.tensor[:, block]
            shape = torch.tensor(tensor.shape[1:], device=self.device)
            coords = torch.cat([(lower + weight).unsqueeze(-1), uv], dim=-1)
            local = ((2 * coords + 1) / shape - 1).flip(-1)
            values = vx.resampling.sample_tensor(tensor, local, mode, 'border')

            # slices extend half their thickness beyond the block ends
            thickness = geometry.thickness[block]
            covered = ((uv >= -0.5) & (uv <= shape[1:] - 0.5)).all(-1)
            covered &= depth >= position[0] - thickness[0] / 2
            covered &= depth <= position[-1] + thickness[-1] / 2
            if mode == 'nearest':
                covered &= count == 0

            total += values * covered
            count += covered

        sampled = total / count.clamp(min=1)
        sampled[:, count == 0] = fill
        if mode == 'nearest':
            sampled = sampled.type(self.dtype)
        return sampled.movedim(0, -1).reshape(*points.shape[:-1], self.num_channels)

    def resample_like(self,
        target: vx.Volume | vx.VolumeGeometry,
        mode: str = 'linear',
        fill: float = 0,
        angle: float | None = 1.0,
        gap: float | None = 2.0,
        coverage: bool = True) -> vx.Volume:
        """
        Resample the slice stack features into the geometry of a target volume.
        See `sample` for how the slices are interpolated. A slice stack whose slices
        form a regular grid is resampled as a volume.

        Args:
            target (Volume or VolumeGeometry): Target volume geometry.
            mode (str, optional): Interpolation mode, either 'linear' or 'nearest'.
            fill (float, optional): Value of voxels not covered by any slice.
            angle (float, optional): Maximum normal angle within a block.
            gap (float, optional): Maximum relative gap within a block.
            coverage (bool, optional): Whether the gap is relative to slice thickness.

        Returns:
            Volume: Resampled volume instance.
        """
        target = vx.cast_volume_geometry(target)

        # a single block of slices that form a regular grid is simply a volume
        blocks = self.split(angle, gap, coverage)
        if len(blocks) == 1 and blocks[0].geometry.is_uniform():
            block = blocks[0]
            matrix = block.geometry.tensor[0].clone()
            matrix[:3, 2] = block.geometry.step
            baseshape = (*block.baseshape[1:], block.num_slices)
            geometry = vx.VolumeGeometry(baseshape, matrix, slice_direction=2)
            volume = vx.Volume(block.tensor.movedim(1, -1), geometry, self.labels)
            return volume.resample_like(target, mode=mode, padding_mode='fill', fill=fill)

        points = target.grid('world', device=self.device)
        sampled = self.sample(points, mode=mode, fill=fill, angle=angle, gap=gap, coverage=coverage)
        return vx.Volume(sampled.movedim(-1, 0), target, self.labels)

    def as_volume(self,
        spacing: str | float = 'min',
        mode: str = 'linear',
        fill: float = 0,
        preserve_tilt: bool = False,
        angle: float | None = 1.0,
        gap: float | None = 2.0,
        coverage: bool = True) -> vx.Volume:
        """
        Resample the slice stack into a single volume that covers every slice. The
        volume grid is aligned with the largest block of slices (see `split`).

        Args:
            spacing (str or float, optional): Slice spacing of the volume, either a
                value or the 'min', 'median', or 'max' slice distance of the block.
            mode (str, optional): Interpolation mode, either 'linear' or 'nearest'.
            fill (float, optional): Value of voxels not covered by any slice.
            preserve_tilt (bool, optional): If True, a tilted block is kept as a
                sheared volume instead of resampled onto an orthogonal grid.
            angle (float, optional): Maximum normal angle within a block.
            gap (float, optional): Maximum relative gap within a block.
            coverage (bool, optional): Whether the gap is relative to slice thickness.

        Returns:
            Volume: Volume of shape $(C, X, Y, N)$.
        """
        target = self.geometry.as_volume(spacing, preserve_tilt, angle=angle, gap=gap, coverage=coverage)
        return self.resample_like(target, mode=mode, fill=fill, angle=angle, gap=gap, coverage=coverage)

    def split_into_volumes(self,
        spacing: str | float = 'min',
        mode: str = 'linear',
        fill: float = 0,
        preserve_tilt: bool = False,
        angle: float | None = 1.0,
        gap: float | None = 2.0,
        coverage: bool = True) -> list[vx.Volume]:
        """
        Split the slice stack into blocks and resample each into its own volume.
        See `split` and `as_volume`.

        Args:
            spacing (str or float, optional): Slice spacing of each volume, either a
                value or the 'min', 'median', or 'max' slice distance of its block.
            mode (str, optional): Interpolation mode, either 'linear' or 'nearest'.
            fill (float, optional): Value of voxels not covered by any slice.
            preserve_tilt (bool, optional): If True, a tilted block is kept as a
                sheared volume instead of resampled onto an orthogonal grid.
            angle (float, optional): Maximum normal angle within a block.
            gap (float, optional): Maximum relative gap within a block.
            coverage (bool, optional): Whether the gap is relative to slice thickness.

        Returns:
            list of Volume: One volume per block.
        """
        # every block is already uniform
        blocks = self.split(angle, gap, coverage)
        return [block.as_volume(spacing, mode, fill, preserve_tilt, angle=None, gap=None) for block in blocks]
