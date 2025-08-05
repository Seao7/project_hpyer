# In file: project_hspec/hspec/io.py

import numpy as np
import os
from .core import HyperCube

# ======================================================================
# ==                      USER FACING FUNCTIONS                     ==
# ======================================================================

def load(filepath: str, wavelengths_path: str = None) -> HyperCube:
    """
    Loads a hyperspectral data file into a HyperCube object.

    This function acts as a dispatcher, determining the correct loader
    to use based on the file extension.

    Args:
        filepath (str): The path to the main data file (.hsd, .dat, .npy).
        wavelengths_path (str, optional): For .npy files, the path to a .txt or .npy
                                           file containing the wavelength values. If not
                                           provided, placeholder indices will be used.

    Returns:
        HyperCube: An instance of the HyperCube class containing the data.
    """
    _, extension = os.path.splitext(filepath.lower())

    if extension in ['.hsd', '.dat']:
        return _load_hsd(filepath)
    elif extension == '.npy':
        return _load_npy(filepath, wavelengths_path)
    else:
        raise ValueError(f"Unsupported file extension: '{extension}'")

# ======================================================================
# ==                  PRIVATE HELPER FUNCTIONS                        ==
# ======================================================================

def _load_npy(filepath: str, wavelengths_path: str) -> HyperCube:
    """Loads a .npy file and returns a HyperCube object."""
    data = np.load(filepath)
    if data.ndim != 3:
        raise ValueError(f"NPY file must contain a 3D array, but shape is {data.shape}")

    wavelengths = None
    if wavelengths_path:
        # Assumes a simple text file with one wavelength per line
        wavelengths = np.loadtxt(wavelengths_path)
    
    # Note: No warning is needed if wavelengths_path is None. The HyperCube is designed for this.
    return HyperCube(data=data, wavelengths=wavelengths, metadata={'source': 'npy'})


def _load_hsd(filepath: str) -> HyperCube:
    """Reads proprietary .hsd or .dat hyperspectral data using file size dispatch."""
    with open(filepath, "rb") as f:
        buffer = f.read()
    
    file_size = len(buffer)
    
    if file_size == 370623040:
        data_raw, header, _, _ = _read_hsc180x(buffer)
    elif file_size == 87630400:
        data_raw, header, _, _ = _read_hsc170x_old(buffer)
    elif file_size == 44315200:
        data_raw, header, _, _ = _read_hsc170x_new(buffer)
    elif file_size == 585755200:
        data_raw, header, _, _ = _read_hsc180x_cl(buffer)
    else:
        raise ValueError(f"Unsupported .hsd/.dat file size: {file_size} bytes")

    # Transpose data to the standard (rows, cols, bands) format.
    data = data_raw.transpose(0, 2, 1)

    metadata = {
        'source': 'hsd',
        'header_size': len(header),
        'original_filesize': file_size,
        'raw_header': header # Store the raw header for potential future use
    }

    # Wavelengths are NOT parsed here. The user must generate them.
    return HyperCube(data=data, wavelengths=None, metadata=metadata)

# --- Internal parsing functions for proprietary HSD formats ---

def _read_hsc180x(buffer):
    X, Y, Z = 1280, 1024, 141
    RAW_len = X * Y * Z * 2
    header = buffer[:-RAW_len]
    dat = np.frombuffer(buffer[len(header):], dtype=np.uint16)
    HSData = dat.reshape((Y, Z, X))
    return HSData, header, Y, X


def _read_hsc180x_cl(buffer):
    X, Y, Z = 1920, 1080, 141
    RAW_len = X * Y * Z * 2
    header = buffer[:-RAW_len]
    dat = np.frombuffer(buffer[len(header):], dtype=np.uint16)
    HSData = dat.reshape((Y, Z, X))
    return HSData, header, Y, X


def _read_hsc170x_old(buffer):
    X, Y, Z = 640, 480, 141
    RAW_len = X * Y * Z * 2
    header = buffer[:-RAW_len]
    dat = np.frombuffer(buffer[len(header):], dtype=np.uint16).astype(np.uint8)
    HSData = dat.reshape((Y, Z, X))
    return HSData, header, Y, X


def _read_hsc170x_new(buffer):
    X, Y, Z = 640, 480, 141
    RAW_len = X * Y * Z
    header = buffer[:-RAW_len]
    dat = np.frombuffer(buffer[len(header):], dtype=np.uint8)
    HSData = dat.reshape((Y, Z, X))
    return HSData, header, Y, X
