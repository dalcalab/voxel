"""
Reading and writing slice stacks.
"""

from __future__ import annotations

import os
import json
import torch
import numpy as np
import voxel as vx

from .volume import NiftiArrayIO


def load_slice_stack(filename: os.PathLike, fmt: str | None = None) -> vx.SliceStack:
    """
    Load a slice stack from a file.

    Args:
        filename (PathLike): The path to the file to load.
        fmt (str, optional): The format of the file. If None, the format is
            determined by the file extension.

    Returns:
        SliceStack: The loaded slice stack.
    """
    vx.io.utility.check_file_readability(filename)
    return _protocol(filename, fmt)().load(filename)


def load_slice_stack_geometry(filename: os.PathLike, fmt: str | None = None) -> vx.SliceStackGeometry:
    """
    Load only the geometry from a slice stack file, without reading pixel data
    into memory.

    Args:
        filename (PathLike): The path to the file to load.
        fmt (str, optional): The format of the file. If None, the format is
            determined by the file extension.

    Returns:
        SliceStackGeometry: The loaded geometry.
    """
    vx.io.utility.check_file_readability(filename)
    return _protocol(filename, fmt)().load_geometry(filename)


def save_slice_stack(stack: vx.SliceStack, filename: os.PathLike, fmt: str | None = None) -> None:
    """
    Save a slice stack to a file.

    Args:
        stack (SliceStack): The slice stack to save.
        filename (PathLike): The path to the file to save.
        fmt (str, optional): The format of the file. If None, the format is
            determined by the file extension.
    """
    proto = _protocol(filename, fmt)
    if fmt is not None:
        filename = proto.enforce_extension(filename)
    proto().save(stack, filename)


def _protocol(filename: os.PathLike, fmt: str | None) -> type:
    """
    The slice stack protocol for a format name, or for the extension of a filename.
    """
    if fmt is None:
        proto = vx.io.utility.find_protocol_by_extension(slice_stack_io_protocols, filename)
        if proto is None:
            raise ValueError(f'cannot determine file format from extension for {filename}')
    else:
        proto = vx.io.utility.find_protocol_by_name(slice_stack_io_protocols, fmt)
        if proto is None:
            raise ValueError(f'unknown file format {fmt}')
    return proto


class NiftiSliceStackIO(NiftiArrayIO):
    """
    IO protocol for storing a slice stack in a nifti file. The slices are stacked
    along the third image dimension and their matrices are held as JSON in a
    header extension. A nifti header cannot represent the slice stack geometry, so
    its transforms are marked as unknown and other software reads the file as
    an unoriented stack of slices.
    """
    name = 'nifti'
    extensions = ('.stack.nii.gz', '.stack.nii')

    def _geometry_from_nifti(self, nii) -> vx.SliceStackGeometry:
        """
        Build a slice stack geometry from the header of a loaded nibabel image.
        Only reads header information, never pixel data.
        """
        matrices = self._slice_stack_from_nifti(nii)
        if matrices is None:
            raise ValueError('nifti file holds a volume, not a slice stack, and must be read with load_volume()')
        x, y, n = (int(d) for d in nii.header['dim'][1:4])
        return vx.SliceStackGeometry((n, x, y), matrices)

    def load_geometry(self, filename: os.PathLike) -> vx.SliceStackGeometry:
        """
        Read only the slice stack geometry from a Nifti file header, without
        loading pixel data.

        Args:
            filename (PathLike): The path to the Nifti file to read.

        Returns:
            SliceStackGeometry: The loaded geometry.
        """
        return self._geometry_from_nifti(self.nib.load(filename))

    def load(self, filename: os.PathLike) -> vx.SliceStack:
        """
        Read a slice stack from a Nifti file.

        Args:
            filename (PathLike): The path to the Nifti file to read.

        Returns:
            SliceStack: The loaded slice stack.
        """
        nii = self.nib.load(filename)
        geometry = self._geometry_from_nifti(nii)
        array = np.asanyarray(nii.dataobj)

        # not supported by torch
        if array.dtype in (np.uint16, np.uint32):
            array = array.astype(np.int32)

        # move the slices, and any channels, to the front
        features = torch.from_numpy(array)
        features = features.permute(3, 2, 0, 1) if features.ndim == 4 else features.permute(2, 0, 1)
        stack = vx.SliceStack(features, geometry)

        # read an embedded label lookup table, if present
        for ext in nii.header.extensions:
            labels = self._labels_from_json(ext.get_content())
            if labels is not None:
                stack.labels = labels
                break

        return stack

    def save(self, stack: vx.SliceStack, filename: os.PathLike) -> None:
        """
        Write a slice stack to a Nifti file.

        Args:
            stack (SliceStack): The slice stack to save.
            filename (PathLike): The path to the Nifti file to write.
        """
        array = stack.tensor.permute(2, 3, 1, 0).detach().cpu().numpy()
        if array.shape[-1] == 1:
            array = np.squeeze(array, -1)
        if array.dtype == bool:
            array = array.astype(np.uint8)

        # without an affine, the header transforms are marked as unknown
        nii = self.nib.Nifti1Image(array, None)
        matrices = stack.geometry.tensor.detach().cpu()

        # the spacing of the first slice gives viewers a sensible aspect ratio
        nii.header['pixdim'][1:4] = matrices[0, :3, :3].norm(dim=0).numpy()
        nii.header['xyzt_units'] = np.asarray(2, dtype=np.uint8) | np.asarray(8, dtype=np.uint8)

        # embed the slice matrices as a json comment extension
        payload = json.dumps({'stack': matrices.tolist()}).encode('utf-8')
        nii.header.extensions.append(self.nib.nifti1.Nifti1Extension('comment', payload))

        # embed the label lookup table as a json comment extension
        if stack.labels:
            payload = self._labels_to_json(stack.labels).encode('utf-8')
            nii.header.extensions.append(self.nib.nifti1.Nifti1Extension('comment', payload))
            nii.header.set_intent('label')

        self.nib.save(nii, filename)


# enabled slice stack IO protocol classes
slice_stack_io_protocols = [
    NiftiSliceStackIO,
]
