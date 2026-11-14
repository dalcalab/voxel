"""
Reading and writing image series.
"""

from __future__ import annotations

import os
import json
import torch
import numpy as np
import voxel as vx

from .volume import NiftiArrayIO


def load_series(filename: os.PathLike, fmt: str | None = None) -> vx.Series:
    """
    Load a series from a file.

    Args:
        filename (PathLike): The path to the file to load.
        fmt (str, optional): The format of the file. If None, the format is
            determined by the file extension.

    Returns:
        Series: The loaded series.
    """
    vx.io.utility.check_file_readability(filename)
    return _protocol(filename, fmt)().load(filename)


def load_series_geometry(filename: os.PathLike, fmt: str | None = None) -> vx.SeriesGeometry:
    """
    Load only the geometry from a series file, without reading pixel data
    into memory.

    Args:
        filename (PathLike): The path to the file to load.
        fmt (str, optional): The format of the file. If None, the format is
            determined by the file extension.

    Returns:
        SeriesGeometry: The loaded geometry.
    """
    vx.io.utility.check_file_readability(filename)
    return _protocol(filename, fmt)().load_geometry(filename)


def save_series(series: vx.Series, filename: os.PathLike, fmt: str | None = None) -> None:
    """
    Save a series to a file.

    Args:
        series (Series): The series to save.
        filename (PathLike): The path to the file to save.
        fmt (str, optional): The format of the file. If None, the format is
            determined by the file extension.
    """
    proto = _protocol(filename, fmt)
    if fmt is not None:
        filename = proto.enforce_extension(filename)
    proto().save(series, filename)


def _protocol(filename: os.PathLike, fmt: str | None) -> type:
    """
    The series protocol for a format name, or for the extension of a filename.
    """
    if fmt is None:
        proto = vx.io.utility.find_protocol_by_extension(series_io_protocols, filename)
        if proto is None:
            raise ValueError(f'cannot determine file format from extension for {filename}')
    else:
        proto = vx.io.utility.find_protocol_by_name(series_io_protocols, fmt)
        if proto is None:
            raise ValueError(f'unknown file format {fmt}')
    return proto


class NiftiSeriesIO(NiftiArrayIO):
    """
    IO protocol for storing a series in a nifti file. The slices are stacked
    along the third image dimension and their matrices are held as JSON in a
    header extension. A nifti header cannot represent the series geometry, so
    its transforms are marked as unknown and other software reads the file as
    an unoriented stack of slices.
    """
    name = 'nifti'
    extensions = ('.series.nii.gz', '.series.nii')

    def _geometry_from_nifti(self, nii) -> vx.SeriesGeometry:
        """
        Build a series geometry from the header of a loaded nibabel image.
        Only reads header information, never pixel data.
        """
        matrices = self._series_from_nifti(nii)
        if matrices is None:
            raise ValueError('nifti file holds a volume, not a series, and must be read with load_volume()')
        x, y, n = (int(d) for d in nii.header['dim'][1:4])
        return vx.SeriesGeometry((n, x, y), matrices)

    def load_geometry(self, filename: os.PathLike) -> vx.SeriesGeometry:
        """
        Read only the series geometry from a Nifti file header, without
        loading pixel data.

        Args:
            filename (PathLike): The path to the Nifti file to read.

        Returns:
            SeriesGeometry: The loaded geometry.
        """
        return self._geometry_from_nifti(self.nib.load(filename))

    def load(self, filename: os.PathLike) -> vx.Series:
        """
        Read series from a Nifti file.

        Args:
            filename (PathLike): The path to the Nifti file to read.

        Returns:
            Series: The loaded series.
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
        series = vx.Series(features, geometry)

        # read an embedded label lookup table, if present
        for ext in nii.header.extensions:
            labels = self._labels_from_json(ext.get_content())
            if labels is not None:
                series.labels = labels
                break

        return series

    def save(self, series: vx.Series, filename: os.PathLike) -> None:
        """
        Write series to a Nifti file.

        Args:
            series (Series): The series to save.
            filename (PathLike): The path to the Nifti file to write.
        """
        array = series.tensor.permute(2, 3, 1, 0).detach().cpu().numpy()
        if array.shape[-1] == 1:
            array = np.squeeze(array, -1)
        if array.dtype == bool:
            array = array.astype(np.uint8)

        # without an affine, the header transforms are marked as unknown
        nii = self.nib.Nifti1Image(array, None)
        matrices = series.geometry.tensor.detach().cpu()

        # the spacing of the first slice gives viewers a sensible aspect ratio
        nii.header['pixdim'][1:4] = matrices[0, :3, :3].norm(dim=0).numpy()
        nii.header['xyzt_units'] = np.asarray(2, dtype=np.uint8) | np.asarray(8, dtype=np.uint8)

        # embed the slice matrices as a json comment extension
        payload = json.dumps({'series': matrices.tolist()}).encode('utf-8')
        nii.header.extensions.append(self.nib.nifti1.Nifti1Extension('comment', payload))

        # embed the label lookup table as a json comment extension
        if series.labels:
            payload = self._labels_to_json(series.labels).encode('utf-8')
            nii.header.extensions.append(self.nib.nifti1.Nifti1Extension('comment', payload))
            nii.header.set_intent('label')

        self.nib.save(nii, filename)


# enabled series IO protocol classes
series_io_protocols = [
    NiftiSeriesIO,
]
