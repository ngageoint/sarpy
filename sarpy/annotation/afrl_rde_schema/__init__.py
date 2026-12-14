"""
This package contains the AFRL RDE schema
"""

__classification__ = 'UNCLASSIFIED'

import os

_the_directory = os.path.split(__file__)[0]


def get_schema_path(version='1.0.0'):
    """
    Location of AFRL/RDE schema file.

    Returns
    -------
    str
        The path to the ARFL/RDE schema.
    """

    if version == '1.0.0':
        return os.path.join(_the_directory, 'afrl_rde_schema_v1.0.0_2022-02-15.xsd')
    else:
        raise ValueError('Got unrecognized version {}'.format(version))
