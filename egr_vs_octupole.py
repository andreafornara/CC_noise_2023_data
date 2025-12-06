# %%
import numpy as np
import pandas as pd
import glob
from datetime import datetime
from matplotlib import pyplot as plt
from scipy.optimize import curve_fit

# Constants
DIRECTORY = './data_2023/'
NOISE_LEVEL = -104  # dBc/Hz
THEORETICAL_EGR = 18.74  # Theoretical emittance growth rate
BASELINE_OFFSET = 1.18  # Baseline offset to subtract

# Calibration parameters
de_um_meas = 13.42
de_um_th = 21.39
de_pixel_meas = 2925.6384803527985
ratio = de_um_meas / de_um_th
alpha = (de_um_meas / ratio) / de_pixel_meas

def linear_func(x, m, c):
    """Linear function for fitting."""
    return m * x + c

# Define COAST measurements with their time ranges and octupole settings
COAST_CONFIG = {
    7:  {'oct': 30,   'start': datetime(2023, 6, 20, 1, 23, 35), 'end': datetime(2023, 6, 20, 1, 32, 0)},
    8:  {'oct': -30,  'start': datetime(2023, 6, 20, 1, 40, 0),  'end': datetime(2023, 6, 20, 1, 47, 0)},
    9:  {'oct': 0,    'start': datetime(2023, 6, 20, 2, 5, 0),   'end': datetime(2023, 6, 20, 2, 20, 0)},
    10: {'oct': 0,    'start': datetime(2023, 6, 20, 2, 5, 0),   'end': datetime(2023, 6, 20, 2, 22, 0)},
    11: {'oct': 30,   'start': datetime(2023, 6, 20, 2, 30, 0),  'end': datetime(2023, 6, 20, 2, 44, 0)},
    12: {'oct': -30,  'start': datetime(2023, 6, 20, 2, 45, 0),  'end': datetime(2023, 6, 20, 2, 51, 0)},
    14: {'oct': 15,   'start': datetime(2023, 6, 20, 3, 27, 0),  'end': datetime(2023, 6, 20, 3, 35, 0)},
    15: {'oct': 7.5,  'start': datetime(2023, 6, 20, 3, 38, 0),  'end': datetime(2023, 6, 20, 3, 45, 0)},
    16: {'oct': 3,    'start': datetime(2023, 6, 20, 3, 48, 30), 'end': datetime(2023, 6, 20, 3, 55, 0)},
}

def load_files_in_range(start_date, end_date):
    """Load parquet files within specified time range."""
    file_list = []
    file_dates = []

    for file in sorted(glob.glob(DIRECTORY + '/*')):
        date_string = file.split('/')[-1][:-8]  # Remove .parquet extension
        year, month, day, hour, minute, second, ms = map(int, date_string.split('.'))
        date = datetime(year, month, day, hour, minute, second, ms)

        if start_date <= date <= end_date:
            file_list.append(file)
            file_dates.append(date)

    return file_list, file_dates

def process_coast(coast_num, config):
    """Process a single COAST measurement and return emittance growth rate."""
    print(f'Processing COAST {coast_num}, octupole = {config["oct"]}')

    # Load files in time range
    file_list, file_dates = load_files_in_range(config['start'], config['end'])
    print(f'  Files: {len(file_list)} ({file_dates[0]} to {file_dates[-1]})')

    # Read parquet files
    df_list = [pd.read_parquet(file) for file in file_list]

    # Extract sigma values and calculate variance
    var_mean_list = []
    var_std_list = []
    good_dates = []

    for df, date in zip(df_list, file_dates):
        sigma = df['SPS.TEST.BSRTCTL/AcquisitionFits'][0]['value']['verFitSigma_px']
        good_sigma = sigma[sigma > 0]

        if len(good_sigma) > 0:
            sigma_mean = np.mean(good_sigma)
            sigma_std = np.std(good_sigma) / np.sqrt(353)

            var_mean_list.append(sigma_mean**2)
            var_std_list.append(2 * sigma_mean * sigma_std)
            good_dates.append(date)

    # Convert to arrays
    var_mean = np.array(var_mean_list)
    var_std = np.array(var_std_list)
    timestamps = np.array([date.timestamp() for date in good_dates])

    print(f'  Good files: {len(good_dates)}')

    # Fit linear function to variance vs time
    fit_params, _ = curve_fit(linear_func, timestamps, var_mean, p0=[1, 0], sigma=var_std)

    # Calculate emittance growth rate
    line = fit_params[0] * timestamps + fit_params[1]
    time_hours = (good_dates[-1] - good_dates[0]).total_seconds() / 3600
    percent_change = (line[-1] - line[0]) / time_hours * alpha

    egr = percent_change - BASELINE_OFFSET
    print(f'  EGR: {percent_change:.2f} μm/h')

    return egr, config['oct']

# Process all COAST measurements
allegr = []
alloct = []

for coast_num, config in COAST_CONFIG.items():
    egr, oct = process_coast(coast_num, config)
    allegr.append(egr)
    alloct.append(oct)

allegr = np.array(allegr)
alloct = np.array(alloct)

# Create the plot
plt.figure(figsize=(20, 10))
plt.rcParams.update({'font.size': 22})

errors = allegr * 0.05

plt.errorbar(alloct, allegr / THEORETICAL_EGR, errors / THEORETICAL_EGR,
             fmt='o', color='blue', label='Emittance Growth Rate from Data')
plt.axhline(y=1.0, color='k', linestyle='--', label='Emittance Growth Rate from theory')

plt.xlabel(r'Octupole strength, $k_{LOD}$ [1/m$^4$]')
plt.ylabel(r'$\frac{d\epsilon_y/dt}{\mathrm{analytical\ prediction}}$')
plt.title(f'Emittance Growth Rate vs Octupole Strength, Noise Level = {NOISE_LEVEL} dBc/Hz')
plt.legend(loc='upper center')
plt.ylim(0, 2)
plt.grid()

plt.tight_layout()
plt.show()
# %%
