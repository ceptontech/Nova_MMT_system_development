import enum

__all__ = ["SensorModel", "LensDistortionModel"]
__all__ += [
    "is_vista_p",
    "is_vista_x",
    "is_apex",
    "is_nova",
    "is_komodo",
    "is_tera",
]
__all__ += ["is_nova_b1m", "is_vista_x120i"]


@enum.unique
class SensorModel(enum.IntEnum):
    VISTA_860_GEN2 = 7
    VISTA_X120 = 10
    SORA_P60 = 11
    VISTA_P60 = 12
    # 13 is reserved
    VISTA_P90 = 14
    SORA_P90 = 15
    VISTA_P61 = 16
    SORA_P61 = 17
    NOVA_A = 18
    # 19 is reserved
    # 20 is reserved
    # 21 is reserved
    APEX_90 = 22
    # 23 is reserved
    VISTA_X90 = 24
    NOVA_B1 = 25
    TERA_TALL = 26
    TERA_SHORT = 27
    SORA_X90 = 28
    # 29 is reserved
    NOVA_B2 = 30
    TERA_A2 = 31
    VISTA_X90_PLUS = 32


@enum.unique
class LensDistortionModel(enum.IntEnum):
    RADIAL = 1
    RADIALT = 2
    DIV = 3
    DIVT = 4
    FOV = 5
    FOVT = 6
    RPOLY = 7
    POLY = 8
    RATIONAL = 9
    LEGACY = 99


def is_vista_p(model: SensorModel) -> bool:
    return model in (
        SensorModel.VISTA_860_GEN2,
        SensorModel.SORA_P60,
        SensorModel.VISTA_P60,
        SensorModel.VISTA_P90,
        SensorModel.SORA_P90,
        SensorModel.VISTA_P61,
        SensorModel.SORA_P61,
    )


def is_vista_x(model: SensorModel) -> bool:
    return model in (
        SensorModel.VISTA_X120,
        SensorModel.NOVA_A,
    )


def is_apex(model: SensorModel) -> bool:
    return model in (
        SensorModel.APEX_90,
        SensorModel.VISTA_X90,
        SensorModel.NOVA_B1,
        SensorModel.SORA_X90,
        SensorModel.NOVA_B2,
    )


def is_nova(model: SensorModel) -> bool:
    return model in (
        SensorModel.NOVA_A,
        SensorModel.NOVA_B1,
        SensorModel.NOVA_B2,
    )


def is_komodo(model: SensorModel) -> bool:
    return model in (SensorModel.NOVA_B2,)


def is_tera(model: SensorModel) -> bool:
    return model in (
        SensorModel.TERA_TALL,
        SensorModel.TERA_SHORT,
        SensorModel.TERA_A2,
        SensorModel.VISTA_X90_PLUS,
    )


def is_type_c_om(model: SensorModel, serial_number: int):
    return (model == SensorModel.APEX_90 and serial_number < 30000) or (
        model == SensorModel.VISTA_X90 and serial_number < 230000
    )


def is_nova_b1m(model: SensorModel, serial_number: int):
    return model == SensorModel.NOVA_B1 and serial_number >= 1058576


def is_vista_x120i(model: SensorModel, serial_number: int):
    return model == SensorModel.VISTA_X90 and serial_number >= 241184
