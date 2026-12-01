from wyrm.types import Data


def create_wyrm_data(data, axes, names, units):
    x = Data(data=data, axes=axes, names=names, units=units)

    return x

