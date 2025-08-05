# In file: project_hspec/hspec/core.py

import numpy as np
from typing import List, Union, Optional, Dict, Any

class HyperCube:
    """
    A class to store and manage a hyperspectral data cube.

    This object acts as a standardized container for the hyperspectral data
    array and its associated metadata, such as the wavelengths for each band.
    All processing and visualization functions in the `hspec` library will
    expect to operate on a HyperCube object.

    Attributes:
        data (np.ndarray): The hyperspectral data stored in a 3D NumPy array
                           with the standard shape of (rows, columns, bands).
        wavelengths (np.ndarray): A 1D NumPy array of wavelengths corresponding
                                  to the bands in the data cube.
        metadata (dict): A dictionary to store any additional information,
                         such as the original file source, sensor type, or
                         header details.
    """
    def __init__(self, 
                 data: np.ndarray, 
                 wavelengths: Optional[Union[List[float], np.ndarray]] = None, 
                 metadata: Optional[Dict[str, Any]] = None):
        """
        Initializes the HyperCube object.

        Args:
            data (np.ndarray): The 3D hyperspectral data cube in (rows, cols, bands) format.
            wavelengths (Optional[...], optional): A list or array of wavelengths. Defaults to None.
            metadata (Optional[...], optional): A dictionary for extra data.
        
        Raises:
            ValueError: If input data is not a 3D array or if provided wavelengths
                        do not match the number of bands.
        """
        # --- Input Validation ---
        if not isinstance(data, np.ndarray) or data.ndim != 3:
            raise ValueError(f"Input 'data' must be a 3D NumPy array, but got shape {data.shape}.")

        self.data = data
        self.wavelengths = None # Initialize as None

        if wavelengths is not None:
            # If wavelengths are provided, validate them
            wl_array = np.asarray(wavelengths)
            if wl_array.ndim != 1:
                raise ValueError("Provided wavelengths must be a 1D array.")
            
            num_bands = data.shape[2]
            num_wavelengths = len(wl_array)
            if num_bands != num_wavelengths:
                raise ValueError(
                    f"Number of bands in data ({num_bands}) does not match the "
                    f"number of provided wavelengths ({num_wavelengths})."
                )
            self.wavelengths = wl_array
        
        self.metadata = metadata if metadata is not None else {}

    def generate_wavelengths(self, start_wl: float, end_wl: float):
        """
        Generates a linear range of wavelengths for the HyperCube.
        This is useful when wavelength data is not available from the source file.

        Args:
            start_wl (float): The wavelength of the first band (e.g., 400).
            end_wl (float): The wavelength of the last band (e.g., 1000).
        
        Raises:
            ValueError: If the number of bands is less than 2, as a range cannot be determined.
        """
        if self.bands < 2:
            raise ValueError("Cannot generate a wavelength range for a cube with fewer than 2 bands.")
        
        print(f"Generating {self.bands} wavelengths from {start_wl}nm to {end_wl}nm.")
        self.wavelengths = np.linspace(start_wl, end_wl, self.bands)

    @property
    def shape(self) -> tuple:
        """Returns the shape of the data cube (rows, cols, bands)."""
        return self.data.shape

    @property
    def bands(self) -> int:
        """Returns the number of spectral bands."""
        return self.data.shape[2]

    def get_band(self, wavelength: float) -> np.ndarray:
        """
        Extracts the 2D data array for the band closest to the given wavelength.
        """
        if self.wavelengths is None:
            raise RuntimeError(
                "Cannot get band by wavelength. Wavelengths have not been defined. "
                "Use `cube.generate_wavelengths(start, end)` first."
            )
        
        band_index = np.argmin(np.abs(self.wavelengths - wavelength))
        print(f"Target wavelength {wavelength}nm matched to band {band_index} at {self.wavelengths[band_index]:.2f}nm.")
        return self.data[:, :, band_index]

    def __repr__(self):
        """Provides a developer-friendly string representation of the object."""
        rows, cols, bands = self.shape
        if self.wavelengths is not None:
            w_min = self.wavelengths.min()
            w_max = self.wavelengths.max()
            wl_range_str = f"wavelength_range=[{w_min:.1f} - {w_max:.1f}]nm"
        else:
            wl_range_str = "wavelengths=UNDEFINED"
        
        return f"HyperCube(shape=({rows}, {cols}, {bands}), {wl_range_str})"
