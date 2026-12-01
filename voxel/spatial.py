"""
Tensor functionality shared by image data with a world-space geometry.
"""

from __future__ import annotations

import torch
import voxel as vx


class SpatialImage:
    """
    Base class of multi-channel image data sampled on a regular in-plane lattice
    with a world-space geometry, i.e. a `Volume` or `SliceStack`. It implements the
    tensor operations that do not depend on the geometry.
    """

    def __init__(self,
        tensor: torch.Tensor,
        geometry: vx.VolumeGeometry | vx.SliceStackGeometry | None = None,
        labels: vx.LabelLookup | None = None) -> None:
        """
        Args:
            tensor (Tensor): Image data tensor with three dimensions and an
                optional leading channel dimension.
            geometry (VolumeGeometry or SliceStackGeometry, optional): Geometry
                matching the image type.
            labels (LabelLookup, optional): A lookup table annotating the integer
                values of a label-mapped image with names and colors.
        """
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
        elif tensor.ndim != 4:
            raise ValueError(f'expected 3D or 4D features, got a {tensor.ndim}D input')
        self._tensor = tensor
        self.geometry = geometry
        self.labels = labels

    # -------------------------------------------------------------------------
    # property getters and setters and core methods
    # -------------------------------------------------------------------------

    @property
    def tensor(self) -> torch.Tensor:
        """
        The image feature tensor, always 4D with a leading channel dimension.
        """
        return self._tensor

    @property
    def labels(self) -> vx.LabelLookup | None:
        """
        The label lookup table annotating the integer values of this image,
        or None if the image has no associated labels.
        """
        return self._labels

    @labels.setter
    def labels(self, labels: vx.LabelLookup | None):
        if labels is not None and not isinstance(labels, vx.LabelLookup):
            raise TypeError(f'image labels must be a LabelLookup or None, got {type(labels).__name__}')
        self._labels = labels

    @property
    def shape(self) -> torch.Size:
        """
        The 4D shape of the image, including channel dimension.
        """
        return self.tensor.shape

    @property
    def baseshape(self) -> torch.Size:
        """
        The 3D shape of the image, excluding channel dimension.
        """
        return self.tensor.shape[1:]

    @property
    def num_channels(self) -> int:
        """
        The number of feature channels (the first image dimension size).
        """
        return self.tensor.shape[0]

    @property
    def device(self) -> torch.device:
        """
        Device of the image tensor.
        """
        return self.tensor.device

    @property
    def dtype(self) -> torch.dtype:
        """
        Datatype of the image tensor.
        """
        return self.tensor.dtype

    def new(self,
        tensor: torch.Tensor,
        geometry: vx.VolumeGeometry | vx.SliceStackGeometry | None = None,
        keep_labels: bool = True) -> SpatialImage:
        """
        Construct a new image instance with the provided features tensor, while
        preserving any unchanged properties of the original image.

        Args:
            tensor (Tensor): The new image tensor replacement.
            geometry (VolumeGeometry or SliceStackGeometry, optional): The new geometry. If None,
                the current geometry will be propagated.
            keep_labels (bool, optional): Whether to propagate the current label
                lookup table to the new image. Should be False for operations
                that no longer produce an integer label map.
        """
        geometry = self.geometry if geometry is None else geometry
        labels = self.labels if keep_labels else None
        return self.__class__(tensor, geometry, labels)

    def copy(self) -> SpatialImage:
        """
        Copy the image instance. Only the data tensor is copied,
        not the underlying geometry.
        """
        return self.new(self.tensor.clone())

    # -------------------------------------------------------------------------
    # numerical and tensor operations for image data manipulation
    # -------------------------------------------------------------------------

    def apply(self, func: callable) -> SpatialImage:
        """
        Apply a function to the image tensor and return a new instance.

        Args:
            func (callable): The function to apply.

        Returns:
            SpatialImage: A new image instance.
        """
        return self.new(func(self.tensor))

    def detach(self) -> SpatialImage:
        """
        Detach the image tensor from the current computational graph.

        Returns:
            SpatialImage: A new image instance with the detached tensor.
        """
        return self.new(self.tensor.detach(), self.geometry.detach())

    def to(self, device: torch.device) -> SpatialImage:
        """
        Move the image tensor to a device.

        Args:
            device (device): The target device.

        Returns:
            SpatialImage: A new image instance with the tensor on the target device.
        """
        if device is None:
            return self
        return self.new(self.tensor.to(device), self.geometry.to(device))

    def cuda(self) -> SpatialImage:
        """
        Move the image tensor to the GPU.

        Returns:
            SpatialImage: A new image instance with the tensor on the GPU.
        """
        return self.new(self.tensor.cuda(), self.geometry.cuda())

    def cpu(self) -> SpatialImage:
        """
        Move the image tensor to the CPU.

        Returns:
            SpatialImage: A new image instance with the tensor on the CPU.
        """
        return self.new(self.tensor.cpu(), self.geometry.cpu())

    def type(self, dtype: torch.dtype) -> SpatialImage:
        """
        Convert the image tensor to a specified data type.

        Args:
            dtype (torch.dtype): The target data type.

        Returns:
            SpatialImage: A new image instance.
        """
        if self.tensor.dtype == dtype:
            return self
        return self.new(self.tensor.type(dtype))

    def float(self) -> SpatialImage:
        """
        Convert the image tensor to float data type.

        Returns:
            SpatialImage: A new float image instance.
        """
        return self.new(self.tensor.float())

    def half(self) -> SpatialImage:
        """
        Convert the image tensor to half-precision float data type.

        Returns:
            SpatialImage: A new half-precision float image instance.
        """
        return self.new(self.tensor.half())

    def int(self) -> SpatialImage:
        """
        Convert the image tensor to integer data type.

        Returns:
            SpatialImage: A new integer image instance.
        """
        return self.new(self.tensor.int())

    def bool(self) -> SpatialImage:
        """
        Convert the image tensor to boolean data type.

        Returns:
            SpatialImage: A new boolean image instance.
        """
        return self.new(self.tensor.bool())

    def max(self, dim: int | None = None) -> SpatialImage | torch.Tensor:
        """
        Get the maximum value in the image tensor.

        Args:
            dim (int, optional): The dimension or dimensions to
                reduce. If None, all dimensions are reduced. If
                the dimension is 0 (channel axis), a single-channel
                image is returned.

        Returns:
            Tensor or SpatialImage: The maximum value(s) or image.
        """
        reduced = self.tensor.amax(dim=dim)
        return self.new(reduced) if dim == 0 else reduced

    def min(self, dim: int | None = None) -> SpatialImage | torch.Tensor:
        """
        Get the minimum value in the image features.

        Args:
            dim (int, optional): The dimension or dimensions to
                reduce. If None, all dimensions are reduced. If
                the dimension is 0 (channel axis), a single-channel
                image is returned.

        Returns:
            Tensor or SpatialImage: The mininum value(s) or image.
        """
        reduced = self.tensor.amin(dim=dim)
        return self.new(reduced) if dim == 0 else reduced

    def sum(self, dim: int | None = None) -> SpatialImage | torch.Tensor:
        """
        Compute the sum of all voxels.

        Args:
            dim (int, optional): The dimension or dimensions to
                reduce. If None, all dimensions are reduced. If
                the dimension is 0 (channel axis), a single-channel
                image is returned.

        Returns:
            Tensor or SpatialImage: The summed value(s) or image.
        """
        reduced = self.tensor.sum(dim=dim)
        return self.new(reduced) if dim == 0 else reduced

    def mean(self, dim: int | None = None) -> SpatialImage | torch.Tensor:
        """
        Compute the mean of all voxels.

        Args:
            dim (int, optional): The dimension or dimensions to
                reduce. If None, all dimensions are reduced. If
                the dimension is 0 (channel axis), a single-channel
                image is returned.

        Returns:
            Tensor or SpatialImage: The mean value(s) or image.
        """
        reduced = self.tensor.mean(dim=dim)
        return self.new(reduced) if dim == 0 else reduced

    def floor(self) -> SpatialImage:
        """
        Apply the floor operation to the image features.

        Returns:
            SpatialImage: A new floored image instance.
        """
        return self.new(self.tensor.floor())

    def ceil(self) -> SpatialImage:
        """
        Apply the ceil operation to the image features.

        Returns:
            SpatialImage: A new ceiled image instance.
        """
        return self.new(self.tensor.ceil())

    def abs(self) -> SpatialImage:
        """
        Compute absolute values of the image features.

        Returns:
            SpatialImage: A new image instance.
        """
        return self.new(self.tensor.abs())

    def exp(self) -> SpatialImage:
        """
        Compute exponential of the elements in the image features.

        Returns:
            SpatialImage: A new exponentiated image instance.
        """
        return self.new(self.tensor.exp())

    def log(self) -> SpatialImage:
        """
        Compute the natural logarithm of the image features.

        Returns:
            SpatialImage: A new log-transformed image instance.
        """
        return self.new(self.tensor.log())

    def sqrt(self) -> SpatialImage:
        """
        Compute the square root of the image features.

        Returns:
            SpatialImage: A new square-rooted image instance.
        """
        return self.new(self.tensor.sqrt())

    def square(self) -> SpatialImage:
        """
        Compute the square of the image features.

        Returns:
            SpatialImage: A new squared image instance.
        """
        return self.new(self.tensor.square())

    def pow(self, exponent: float) -> SpatialImage:
        """
        Compute the power of the image features.

        Args:
            exponent (float): The exponent value.

        Returns:
            SpatialImage: A new powered image instance.
        """
        return self.new(self.tensor.pow(exponent))

    def isnan(self) -> SpatialImage:
        """
        Compute a mask of NaN values in the image.

        Returns:
            SpatialImage: A new image mask instance.
        """
        return self.new(self.tensor.isnan())

    def clamp(self,
        min: float | None = None,
        max: float | None = None,
        inplace: bool = False) -> SpatialImage:
        """
        Clamp the values in the image tensor.

        Args:
            min (float, optional): Minimum value to clamp to.
            max (float, optional): Maximum value to clamp to.
            inplace (bool): Whether to perform the operation in-place.

        Returns:
            SpatialImage: A new (if not in-place) clamped image instance.
        """
        if inplace:
            return self.new(self.tensor.clamp_(min=min, max=max))
        else:
            return self.new(self.tensor.clamp(min=min, max=max))

    def maximum(self, other: SpatialImage) -> SpatialImage:
        """
        Computes the element-wise maximum between two images.

        Args:
            other (SpatialImage): The input image to compare against.

        Returns:
            SpatialImage: A maximized image instance.
        """
        return self.new(self.tensor.maximum(other.tensor))

    def minimum(self, other: SpatialImage) -> SpatialImage:
        """
        Computes the element-wise minimum between two images.

        Args:
            other (SpatialImage): The input image to compare against.

        Returns:
            SpatialImage: A minimized image instance.
        """
        return self.new(self.tensor.minimum(other.tensor))

    def all(self, dim: int | None = None) -> SpatialImage | torch.Tensor:
        """
        Check if all elements in the image are True.

        Args:
            dim (int, optional): The dimension or dimensions to
                reduce. If None, all dimensions are reduced. If
                the dimension is 0 (channel axis), a single-channel
                image is returned.

        Returns:
            Tensor or SpatialImage: The all-True value(s) or image.
        """
        kwargs = {} if dim is None else {'dim': dim}
        reduced = self.tensor.all(**kwargs)
        return self.new(reduced) if dim == 0 else reduced

    def any(self, dim: int | None = None) -> SpatialImage | torch.Tensor:
        """
        Check if any elements in the image are True.

        Args:
            dim (int, optional): The dimension or dimensions to
                reduce. If None, all dimensions are reduced. If
                the dimension is 0 (channel axis), a single-channel
                image is returned.

        Returns:
            Tensor or SpatialImage: The any-True value(s) or image.
        """
        kwargs = {} if dim is None else {'dim': dim}
        reduced = self.tensor.any(**kwargs)
        return self.new(reduced) if dim == 0 else reduced

    def zeros_like(self,
        channels: int | None = None,
        dtype: torch.dtype | None = None) -> SpatialImage:
        """
        Create an image of zeros with the same geometry and
        device as the current instance.

        Args:
            channels (int, optional): Number of channels in the new image.
                If None, will default to the existing number.
            dtype (torch.dtype, optional): Target data type.

        Returns:
            SpatialImage: A new image instance filled with zeros.
        """
        channels = channels or self.num_channels
        dtype = dtype or self.dtype
        return self.geometry.zeros_like(channels, dtype=dtype)

    def ones_like(self,
        channels: int | None = None,
        dtype: torch.dtype | None = None) -> SpatialImage:
        """
        Create an image of ones with the same geometry and
        device as the current instance.

        Args:
            channels (int, optional): Number of channels in the new image.
                If None, will default to the existing number.
            dtype (torch.dtype, optional): Target data type.

        Returns:
            SpatialImage: A new image instance filled with ones.
        """
        channels = channels or self.num_channels
        dtype = dtype or self.dtype
        return self.geometry.ones_like(channels, dtype=dtype)

    def full_like(self,
        fill: float,
        channels: int | None = None,
        dtype: torch.dtype | None = None) -> SpatialImage:
        """
        Create an image filled with a specific value and with the same
        geometry and device as the current instance.

        Args:
            fill (float): The fill value.
            channels (int, optional): Number of channels in the new image.
                If None, will default to the existing number.
            dtype (torch.dtype, optional): Target data type.

        Returns:
            SpatialImage: A new filled image instance.
        """
        channels = channels or self.num_channels
        dtype = dtype or self.dtype
        return self.geometry.full_like(fill, channels, dtype=dtype)

    def rand_like(self,
        channels: int | None = None,
        dtype: torch.dtype | None = None) -> SpatialImage:
        """
        Create an image of random values with the same geometry and
        device as the current instance. Values are sampled from a uniform
        distribution on the interval [0, 1).

        Args:
            channels (int, optional): Number of channels in the new image.
                If None, will default to the existing number.
            dtype (torch.dtype, optional): Target data type.

        Returns:
            SpatialImage: A new random image instance.
        """
        channels = channels or self.num_channels
        return self.geometry.rand_like(channels, dtype=dtype)

    def randn_like(self,
        channels: int | None = None,
        dtype: torch.dtype | None = None) -> SpatialImage:
        """
        Create an image of random values with the same geometry and
        device as the current instance. Values are sampled from a normal
        distribution with mean 0 and variance 1

        Args:
            channels (int, optional): Number of channels in the new image.
                If None, will default to the existing number.
            dtype (torch.dtype, optional): Target data type.

        Returns:
            SpatialImage: A new random image instance.
        """
        channels = channels or self.num_channels
        return self.geometry.randn_like(channels, dtype=dtype)

    def isin(self, elements: torch.Tensor) -> SpatialImage:
        """
        Tests if each element of `elements` is in the image.

        Args:
            elements (Tensor or Scalar): Values against which to test each voxel.

        Returns:
            SpatialImage: A boolean image that is True when a voxel value is
                in `elements` and False otherwise.
        """
        if isinstance(elements, (list, tuple)):
            elements = torch.tensor(elements, device=self.device)
        return self.new(torch.isin(self.tensor, elements))

    def unique(self, **kwargs) -> torch.Tensor:
        """
        Compute the unique elements of image.

        Args:
            **kwargs (Any): Additional arguments passed to the underlying
                call to `torch.unique()`.

        Returns:
            Tensor: The output list of unique scalar elements.
        """
        return self.tensor.unique(**kwargs)

    def quantile(self, q: float) -> torch.Tensor:
        """
        Compute the q-th quantile of the voxel data.

        Args:
            q (float): A scalar quantile in the range [0, 1].

        Returns:
            Tensor: The quantile scalar value.
        """
        if q < 0 or q > 1:
            raise ValueError(f'quantile must be between 0 and 1, got {q}')
        if q == 0:
            return self.tensor.min()
        if q == 1:
            return self.tensor.max()
        flattened = self.tensor.flatten()
        if q > 0.5:
            k = int(flattened.numel() * (1.0 - q)) + 1
            return flattened.topk(k, largest=True, sorted=False).values.min()
        else:
            k = int(flattened.numel() * q) + 1
            return flattened.topk(k, largest=False, sorted=False).values.max()

    def softmax(self, dim: int = 0) -> SpatialImage | torch.Tensor:
        """
        Apply a softmax along a dimension of the image tensor.

        Args:
            dim (int, optional): The dimension along which to apply the softmax.
                Defaults to the channel axis (0), in which case an image is returned.

        Returns:
            Tensor or SpatialImage: Softmaxed probabilities.
        """
        reduced = self.tensor.softmax(dim=dim)
        return self.new(reduced, keep_labels=False) if dim == 0 else reduced

    def argmax(self, dim: int | None = None) -> SpatialImage | torch.Tensor:
        """
        Get the maximum index in the image tensor.

        Args:
            dim (int, optional): The dimension or dimensions to
                reduce. If None, all dimensions are reduced. If
                the dimension is 0 (channel axis), a single-channel
                image is returned.

        Returns:
            Tensor or SpatialImage: The maximum indices or image.
        """
        reduced = self.tensor.argmax(dim=dim)
        return self.new(reduced) if dim == 0 else reduced

    def recode(self,
        mapping: vx.LabelLookup | torch.Tensor | list,
        reverse: bool = False,
        background: bool = False) -> SpatialImage:
        """
        Remap the integer label values of the image via a lookup.

        In the forward direction, the image is treated as an index map and each
        voxel value `i` is replaced with `mapping[i]`. In the reverse direction,
        each voxel value is replaced with its position in `mapping` (the inverse
        operation).

        A `LabelLookup` is treated as its ordered integer `indices`. When the
        forward direction is used with a `LabelLookup`, the recoded voxel values
        are the real label values it describes, so the lookup is attached to the
        returned image as its `labels`.

        Args:
            mapping (LabelLookup or Tensor or list): The ordered values to map
                index positions to.
            reverse (bool, optional): Map values back to their index positions.
            background (bool, optional): Prepend the background label 0 to
                `mapping` (unless already present) so it occupies the first index.

        Returns:
            SpatialImage: A new label-map image with remapped values.
        """
        assert self.num_channels == 1, f'cannot recode image with {self.num_channels} channels'
        assert not torch.is_floating_point(self.tensor), f'recode requires image of type int, got {self.dtype}'
        recoded = vx.labels.recode(self.tensor, mapping, reverse=reverse, background=background)
        image = self.new(recoded, keep_labels=False)
        if not reverse and isinstance(mapping, vx.LabelLookup):
            image.labels = mapping
        return image

    def onehot(self,
        labels: int | torch.Tensor | vx.LabelLookup = -1,
        background: bool = False) -> SpatialImage:
        """
        One hot encode a label image, with one channel per class.

        Args:
            labels (int or Tensor or LabelLookup, optional): The classes to encode.
                If an integer, it is the total number of classes (with -1 inferring
                one greater than the largest voxel value). If a tensor or lookup of
                label values, the image is first recoded so those values map to the
                one-hot channels, in order.
            background (bool, optional): When `labels` is a tensor or lookup, reserve
                the first channel for the background label 0 (unless already present).

        Returns:
            SpatialImage: The one-hot encoded image.
        """
        assert self.num_channels == 1, f'cannot one hot image with {self.num_channels} channels'
        assert not torch.is_floating_point(self.tensor), f'one hot requires image of type int, got {self.dtype}'
        tensor = vx.labels.onehot(self.tensor.squeeze(0), labels=labels, background=background)
        return self.new(tensor, keep_labels=False)

    def collapse(self,
        labels: torch.Tensor | vx.LabelLookup = None,
        background: bool = False) -> SpatialImage:
        """
        Collapse a multi-channel (one-hot or probabilistic) image into a single
        channel label map. This is the inverse of `onehot`.

        The channel axis is reduced with an argmax, and the resulting per-voxel
        channel index is optionally recoded into label values.

        Args:
            labels (Tensor or LabelLookup, optional): The label values that the
                channels correspond to. If None, the channel indices are returned
                directly. If a tensor or lookup, the channel index is recoded into
                the corresponding label value.
            background (bool, optional): When `labels` is provided, treat the first
                channel as the background label 0 (unless already present).

        Returns:
            SpatialImage: A single-channel label map image.
        """
        reduced = vx.labels.collapse(self.tensor, labels=labels, background=background)
        image = self.new(reduced, keep_labels=False)
        if isinstance(labels, vx.LabelLookup):
            image.labels = labels
        return image

    # -------------------------------------------------------------------------
    # indexing / operator overloads for tensor-style voxel data manipulation
    # -------------------------------------------------------------------------

    # assignment

    def __getitem__(self, indexing) -> torch.Tensor | SpatialImage:
        # a regular boolean tensor-based indexing should be treated the
        # same as it would for a normal tensor
        if isinstance(indexing, torch.Tensor):
            return self.tensor[indexing]
        # the same goes for boolean image indexing (in which case we'll
        # just use the underlying tensor)
        elif isinstance(indexing, SpatialImage):
            return self.tensor[self._conform_mask(indexing)]
        elif isinstance(indexing, list):
            # a list of indices should be treated as a list of channel reshuffling indices
            if not all(isinstance(i, int) for i in indexing):
                raise ValueError('channel list indexing must be a list of integers')
            return self.new(self.tensor[indexing])
        # in all circumstances (ex: slicing tuple or bounding box), call
        # the crop function which actually returns a new image
        return self.crop(indexing)

    def _conform_mask(self, indexing: SpatialImage) -> torch.Tensor:
        # if we get a one-channel boolean mask for the indexing,
        # we should auto-broadcast it to match the target channels
        indexing = indexing.tensor
        if indexing.shape[0] == 1 and self.num_channels > 1:
            indexing = indexing.expand(self.num_channels, -1, -1, -1)
        return indexing

    def __setitem__(self, indexing, value) -> None:
        if isinstance(indexing, SpatialImage):
            indexing = self._conform_mask(indexing)
        self.tensor[_cast_image_as_tensor(indexing)] = _cast_image_as_tensor(value)

    def __contains__(self, item) -> bool:
        return item in self.tensor

    # comparison operators

    def __eq__(self, other) -> SpatialImage:
        return self.new(self.tensor == _cast_image_as_tensor(other), keep_labels=False)

    def __ne__(self, other) -> SpatialImage:
        return self.new(self.tensor != _cast_image_as_tensor(other), keep_labels=False)

    def __lt__(self, other) -> SpatialImage:
        return self.new(self.tensor < _cast_image_as_tensor(other), keep_labels=False)

    def __le__(self, other) -> SpatialImage:
        return self.new(self.tensor <= _cast_image_as_tensor(other), keep_labels=False)

    def __gt__(self, other) -> SpatialImage:
        return self.new(self.tensor > _cast_image_as_tensor(other), keep_labels=False)

    def __ge__(self, other) -> SpatialImage:
        return self.new(self.tensor >= _cast_image_as_tensor(other), keep_labels=False)

    # unary operators

    def __pos__(self) -> SpatialImage:
        return self.new(+self.tensor)

    def __neg__(self) -> SpatialImage:
        return self.new(-self.tensor)

    # binary operators

    def __and__(self, other) -> SpatialImage:
        return self.new(self.tensor & _cast_image_as_tensor(other))

    def __or__(self, other) -> SpatialImage:
        return self.new(self.tensor | _cast_image_as_tensor(other))

    def __xor__(self, other) -> SpatialImage:
        return self.new(self.tensor ^ _cast_image_as_tensor(other))

    def __add__(self, other) -> SpatialImage:
        return self.new(self.tensor + _cast_image_as_tensor(other))

    def __radd__(self, other) -> SpatialImage:
        return self.new(_cast_image_as_tensor(other) + self.tensor)

    def __sub__(self, other) -> SpatialImage:
        return self.new(self.tensor - _cast_image_as_tensor(other))

    def __rsub__(self, other) -> SpatialImage:
        return self.new(_cast_image_as_tensor(other) - self.tensor)

    def __mul__(self, other) -> SpatialImage:
        return self.new(self.tensor * _cast_image_as_tensor(other))

    def __rmul__(self, other) -> SpatialImage:
        return self.new(_cast_image_as_tensor(other) * self.tensor)

    def __truediv__(self, other) -> SpatialImage:
        return self.new(self.tensor / _cast_image_as_tensor(other))

    def __rtruediv__(self, other) -> SpatialImage:
        return self.new(_cast_image_as_tensor(other) / self.tensor)

    def __pow__(self, other) -> SpatialImage:
        return self.new(self.tensor ** _cast_image_as_tensor(other))

    # assignment operators

    def __iadd__(self, other) -> None:
        self._tensor += _cast_image_as_tensor(other)
        return self

    def __isub__(self, other) -> None:
        self._tensor -= _cast_image_as_tensor(other)
        return self

    def __imul__(self, other) -> None:
        self._tensor *= _cast_image_as_tensor(other)
        return self

    def __itruediv__(self, other) -> None:
        self._tensor /= _cast_image_as_tensor(other)
        return self



def _cast_image_as_tensor(other: object) -> object:
    """
    If provided a SpatialImage, cast to a Tensor, otherwise return the input.
    """
    return other.tensor if isinstance(other, SpatialImage) else other
