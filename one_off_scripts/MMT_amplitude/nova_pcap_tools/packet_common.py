import ctypes

__all__ = ["lazy_property", "bit_field", "int_property", "str_property"]


class lazy_property:
    def __init__(self, func):
        self.__doc__ = getattr(func, "__doc__")
        self.func = func

    def __get__(self, instance, cls):
        if instance is None:
            return self
        value = self.func(instance)
        setattr(instance, self.func.__name__, value)
        return value


def bit_field(buffer: str, length: int, start: int):
    mask = (1 << length) - 1
    offset = start - length + 1

    @property
    def prop(self) -> int:
        return (getattr(self, buffer) >> offset) & mask

    @prop.setter
    def prop(self, value: int):
        buffer_value = getattr(self, buffer)
        buffer_mask = mask << offset
        buffer_value = (buffer_value & (~buffer_mask)) | ((value << offset) & buffer_mask)
        setattr(self, buffer, buffer_value)

    return prop


def int_property(buffer: str, buffer_size: int, byteorder: str = "little"):
    @property
    def prop(self) -> int:
        return int.from_bytes(getattr(self, buffer), byteorder=byteorder)

    @prop.setter
    def prop(self, value: int):
        setattr(
            self,
            buffer,
            (ctypes.c_byte * buffer_size).from_buffer_copy(value.to_bytes(buffer_size, byteorder=byteorder)),
        )

    return prop


def str_property(buffer: str, buffer_size: int, encoding: str = "ascii"):
    @property
    def prop(self) -> str:
        return bytes(getattr(self, buffer)).decode()

    @prop.setter
    def prop(self, value: str):
        setattr(
            self,
            buffer,
            (ctypes.c_byte * buffer_size).from_buffer_copy(value.encode(encoding=encoding)),
        )

    return prop
