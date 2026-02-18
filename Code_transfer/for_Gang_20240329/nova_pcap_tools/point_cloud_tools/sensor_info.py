import ctypes
import dataclasses
from typing import List

from .daq.sensor_info import C_CeptonSensor


@dataclasses.dataclass
class SensorInfo:
    serial_number: int
    model_name: str
    model: int
    firmware_version: int
    return_count: int
    channel_count: int
    temperature: int
    temperatures: List[int] = dataclasses.field(default_factory=list)

    @classmethod
    def from_c(cls, c_sensor: C_CeptonSensor):
        sensor_info = cls(
            serial_number=c_sensor.serial_number,
            model_name=ctypes.cast(c_sensor.model_name, ctypes.c_char_p).value.decode(),
            model=c_sensor.model,
            firmware_version=c_sensor.firmware_version,
            return_count=c_sensor.return_count,
            channel_count=c_sensor.channel_count,
            temperature=c_sensor.temperature,
        )
        total_len = len(c_sensor.payload)
        cursor = 0
        while cursor + 3 < total_len:
            payload_len = int.from_bytes(
                c_sensor.payload[cursor + 2 : cursor + 4],
                byteorder="little",
            )
            if payload_len == 0 or cursor + payload_len > total_len:
                break
            payload_type = int.from_bytes(
                c_sensor.payload[cursor : cursor + 2],
                byteorder="little",
            )
            if payload_type == 0x1671:
                for i in range(16):
                    temperature = int.from_bytes(
                        c_sensor.payload[cursor + 36 + i * 2 : cursor + 38 + i * 2],
                        byteorder="little",
                    )
                    temperature = temperature / 100 - 273.15
                    sensor_info.temperatures.append(temperature)
            cursor += payload_len

        return sensor_info

    def to_c(self) -> C_CeptonSensor:
        c_sensor_info = C_CeptonSensor()
        c_sensor_info.info_size = ctypes.sizeof(C_CeptonSensor)
        c_sensor_info.serial_number = self.serial_number
        c_sensor_info.handle = 0
        c_sensor_info.model_name = (ctypes.c_uint8 * 28).from_buffer_copy(self.model_name.encode())
        c_sensor_info.model = self.model
        c_sensor_info.model_reserved = 0
        c_sensor_info.part_number = 0
        c_sensor_info.firmware_version = self.firmware_version
        c_sensor_info.power_up_timestamp = 0
        c_sensor_info.time_sync_offset = 0
        c_sensor_info.time_sync_drift = 0
        c_sensor_info.return_count = self.return_count
        c_sensor_info.channel_count = self.channel_count
        c_sensor_info.status_flags = 0
        c_sensor_info.temperature = self.temperature
        return c_sensor_info
