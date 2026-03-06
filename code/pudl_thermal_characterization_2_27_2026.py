#%% Import libraries
import pandas as pd
import numpy as np
import duckdb as DUCK
import os

#%% User Inputs
final_year = 2024 # final year in EPA CEMS data
num_years = 3 # number of historical years to include in the analysis
min_stbl_lvl_consecutive_hours = 8 # number of consecutive hours at a load factor to be considered stable
state_filter = True
states = ['CA']
states_str = ','.join(f"'{s}'" for s in states)
eia_monthly_generators_report_date = "2025-01-01"
eia_epa_mapping_year = 2024

#%% Pudl Imports
def pudl_query(query_str):
    con = DUCK.connect()
    df = con.execute(query_str).df()
    return df

if state_filter:
    epa_cems_str = f"""
    SELECT *
    FROM 's3://pudl.catalyst.coop/nightly/core_epacems__hourly_emissions.parquet'
    WHERE year <= {final_year} AND year >= {final_year - num_years} AND state IN ({states_str})
    """
    eia_860_str = f"""
    SELECT *
    FROM 's3://pudl.catalyst.coop/nightly/out_eia__monthly_generators.parquet'
    WHERE report_date = '{eia_monthly_generators_report_date}' AND state IN ({states_str})
    """
    
else:
    epa_cems_str = f"""
    SELECT *
    FROM 's3://pudl.catalyst.coop/nightly/core_epacems__hourly_emissions.parquet'
    WHERE year <= {final_year} AND year >= {final_year - num_years}
    """
    eia_860_str = f"""
    SELECT *
    FROM 's3://pudl.catalyst.coop/nightly/out_eia__monthly_generators.parquet'
    WHERE report_date = '{eia_monthly_generators_report_date}'
    """


eia_epa_mapping_str = f"""
SELECT *
FROM 's3://pudl.catalyst.coop/nightly/core_epa__assn_eia_epacamd.parquet'
WHERE report_year = '{eia_epa_mapping_year}' 
"""
eia_923_str = f"""
SELECT *
FROM 's3://pudl.catalyst.coop/nightly/core_eia923__monthly_generation_fuel.parquet'
WHERE report_date = '{eia_monthly_generators_report_date}' 
"""

#%%
epa_cems_df = pudl_query(epa_cems_str)

#%%
eia_860_df = pudl_query(eia_860_str)
eia_923_df = pudl_query(eia_923_str)
eia_epa_mapping_df = pudl_query(eia_epa_mapping_str)

#%%
epa_plant_unit_pairs = epa_cems_df[['plant_id_epa', 'emissions_unit_id_epa']].drop_duplicates() 

#%%
epa_op_char_output_df = pd.DataFrame([])

# estimate the min stable level for the unit by finding the smallest bin with at least 5 consecutve operating hours
def min_stable_level(hourly_plant_unit_df, consecutive_hours):
    min_stbl_lvl_df = hourly_plant_unit_df.sort_values("operating_datetime_utc").copy()
    bins = sorted(min_stbl_lvl_df["load_factor_bin"].dropna().unique())

    for candidate_bin in bins[1:]:
        d = min_stbl_lvl_df[min_stbl_lvl_df["load_factor_bin"] == candidate_bin].copy()
        run_id = d["operating_datetime_utc"].diff().dt.total_seconds().div(3600).ne(1).cumsum()
        if d.groupby(run_id).size().max() >= consecutive_hours:
            return candidate_bin, candidate_bin.left.max()


# estimate min up and down times by finding the smallest bins operating a) at or above min stbl level and b) at 0
def min_up_down_times(hourly_plant_unit_df, min_stbl_lvl):
    up_down_df = hourly_plant_unit_df.sort_values("operating_datetime_utc").copy()

    up_df = up_down_df[up_down_df["load_factor_bin"] >= min_stbl_lvl].copy()
    up_run_id = up_df["operating_datetime_utc"].diff().dt.total_seconds().div(3600).ne(1).cumsum()
    up_run_sizes = up_df.groupby(up_run_id).size()
    min_up_time = up_run_sizes.min()
    min_up_run_id = up_run_sizes.idxmin()
    min_up_datetime_utc = up_df.groupby(up_run_id)["operating_datetime_utc"].min().loc[min_up_run_id]

    down_df = up_down_df[up_down_df["load_factor"].isna()].copy()
    down_run_id = down_df["operating_datetime_utc"].diff().dt.total_seconds().div(3600).ne(1).cumsum()
    down_run_sizes = down_df.groupby(down_run_id).size()
    min_down_time = down_run_sizes.min()
    min_down_run_id = down_run_sizes.idxmin()
    min_down_datetime_utc = down_df.groupby(down_run_id)["operating_datetime_utc"].min().loc[min_down_run_id]

    return min_up_time, min_down_time, min_up_datetime_utc, min_down_datetime_utc

# estimate heat rates at min stable level and at max load_factor_bin
def heat_rate(hourly_plant_unit_df, min_stbl_lvl):
    heat_rates_df = hourly_plant_unit_df.copy()
    heat_rates_df = heat_rates_df.dropna(subset=["load_factor", "heat_rate_mmbtu_per_MWh"])

    max_lf_bin = heat_rates_df["load_factor_bin"].max()
    max_lf_df = heat_rates_df[heat_rates_df["load_factor_bin"] == max_lf_bin]
    max_lf_hr = max_lf_df["heat_rate_mmbtu_per_MWh"].median()

    min_stbl_df = heat_rates_df[heat_rates_df["load_factor_bin"] == min_stbl_lvl]
    min_stbl_hr = min_stbl_df["heat_rate_mmbtu_per_MWh"].median()

    return max_lf_hr, min_stbl_hr

# estimate ramp rates by adding a ramp_rate column to the dataframe as the MWh delta/h delta, then group these into 20 bins and set the median of the highest bin to be the ramp_up rate and the median of th elowest to be the ramp down rate
def ramp_rate(hourly_plant_unit_df):
    ramp_df = hourly_plant_unit_df.sort_values("operating_datetime_utc").copy()
    ramp_df["time_delta"] = ramp_df["operating_datetime_utc"].diff().dt.total_seconds().div(3600)
    ramp_df["mwh_delta"] = ramp_df["gross_load_MWh"].diff()
    ramp_df["ramp_rate"] = ramp_df["mwh_delta"] / ramp_df["time_delta"]
    ramp_df = ramp_df.dropna(subset=["ramp_rate"])

    ramp_df["ramp_rate_bin"] = pd.qcut(ramp_df["ramp_rate"], q=20, duplicates="drop")

    low_bin = ramp_df["ramp_rate_bin"].min()
    high_bin = ramp_df["ramp_rate_bin"].max()
    ramp_down_rate = ramp_df[ramp_df["ramp_rate_bin"] == low_bin]["ramp_rate"].median()
    ramp_up_rate = ramp_df[ramp_df["ramp_rate_bin"] == high_bin]["ramp_rate"].median()

    return ramp_up_rate, ramp_down_rate


def build_op_char_df(plant_id, unit_id):
    epa_cems_plant_unit_df = epa_cems_df[(epa_cems_df['plant_id_epa'] == plant_id) & (epa_cems_df['emissions_unit_id_epa'] == unit_id)]
    max_gross_load_mw = epa_cems_plant_unit_df['gross_load_mw'].max()
    # set load factor and heat rate data to NAN if load_factor is less than .02
    epa_cems_plant_unit_df['load_factor'] = epa_cems_plant_unit_df['gross_load_mw'] / max_gross_load_mw
    epa_cems_plant_unit_df['gross_load_MWh'] = epa_cems_plant_unit_df['gross_load_mw'] * epa_cems_plant_unit_df['operating_time_hours']
    epa_cems_plant_unit_df['heat_rate_mmbtu_per_MWh'] = epa_cems_plant_unit_df['heat_content_mmbtu'] / epa_cems_plant_unit_df['gross_load_MWh']
    epa_cems_plant_unit_df['operating_datetime_utc'] = pd.to_datetime(epa_cems_plant_unit_df['operating_datetime_utc'])
    epa_cems_plant_unit_df['time_delta'] = epa_cems_plant_unit_df['operating_datetime_utc'].diff().dt.total_seconds().div(3600)
    valid_load_factors = epa_cems_plant_unit_df['load_factor'].dropna()
    if valid_load_factors.nunique() > 1:
        epa_cems_plant_unit_df['load_factor_bin'] = pd.cut(
            epa_cems_plant_unit_df['load_factor'],
            bins=10,
            right=True,
            include_lowest=False
        )
        min_stbl_lvl_bin, min_stbl_lvl = min_stable_level(epa_cems_plant_unit_df, min_stbl_lvl_consecutive_hours)
        max_lf_hr, min_stbl_hr = heat_rate(epa_cems_plant_unit_df, min_stbl_lvl_bin)
        min_up_time, min_down_time, min_up_datetime_utc, min_down_datetime_utc = min_up_down_times(epa_cems_plant_unit_df, min_stbl_lvl_bin)
        ramp_up_rate, ramp_down_rate = ramp_rate(epa_cems_plant_unit_df)
    else:
        epa_cems_plant_unit_df['load_factor_bin'] = np.nan
        min_stbl_lvl = np.nan
        max_lf_hr = np.nan
        min_stbl_hr = np.nan
        min_up_time = np.nan
        min_down_time = np.nan
        min_up_datetime_utc = np.nan
        min_down_datetime_utc = np.nan
        ramp_up_rate = np.nan
        ramp_down_rate = np.nan    

    plant_unit_op_char_df = pd.DataFrame({
        'plant_id_epa': [plant_id],
        'emissions_unit_id_epa': [unit_id],
        'max_gross_load_mw': [max_gross_load_mw],
        'min_stable_level': [min_stbl_lvl],
        'min_up_time_hr': [min_up_time],
        'min_down_time_hr': [min_down_time],
        'heat_rate_at_max_load_factor_mmbtu_per_mwh': [round(max_lf_hr, 2)],
        'heat_rate_at_min_stable_level_mmbtu_per_mwh': [round(min_stbl_hr, 2)],
        'ramp_up_rate_fraction_of_max_gross_load_per_min': [round(ramp_up_rate/max_gross_load_mw/60, 2)],
        'ramp_down_rate_fraction_of_max_gross_load_per_min': [round(ramp_down_rate/max_gross_load_mw/60, 2)]
    })

    return plant_unit_op_char_df

#%%
for index, row in epa_plant_unit_pairs.iterrows():
    plant_id = row['plant_id_epa']
    unit_id = row['emissions_unit_id_epa']
    plant_unit_op_char_df = build_op_char_df(plant_id, unit_id)
    epa_op_char_output_df = pd.concat([epa_op_char_output_df, plant_unit_op_char_df])

#%%
epa_op_char_output_df.to_csv('epa_op_char_output_df.csv', index=False)

#%%
# Conver

#####################################################################################################################################################################################################################################################--------------------------------------------------------------
# Define consistent column names
plant_id_eia_col_id = 'plant_id_eia'
plant_id_epa_col_id = 'plant_id_epa'
emissions_unit_id_col_id = 'unit_code'
emissions_unit_id_epa_col_id = 'emissions_unit_id_epa'
generator_id_col_id = 'generator_id'
generator_id_epa_col_id = 'generator_id_epa'
operating_year_col_id = 'operating_year'
planned_retirement_year_col_id = 'planned_retirement_year'
nameplate_capacity_mw_col_id = 'nameplate_capacity_mw'
max_summer_cap_mw_col_id = 'max_summer_cap_mw'
max_winter_cap_mw_col_id = 'max_winter_cap_mw'
minimum_load_mw_col_id = 'minimum_load_mw'
prime_mover_col_id = 'prime_mover'
technology_col_id = 'technology'
load_factor_col_id = 'load_factor'
heat_rate_mmbtu_per_mwh_col_id = 'heat_rate_mmbtu_per_mwh'
datetime_utc_col_id = 'datetime_utc'
date_col_id = 'date'
year_col_id = 'year'
month_col_id = 'month'
state_col_id = 'state'
county_col_id = 'county'
operating_time_hours_col_id = 'operating_time_hours'
gross_load_mw_col_id = 'gross_load_mw'
net_gen_mw_col_id = 'net_generation_mwh'
fuel_consumed_for_electricity_mmbtu_col_id = 'fuel_consumed_for_electricity_mmbtu'
heat_content_mmbtu_col_id = 'heat_content_mmbtu'
onsite_usage_share_col_id = 'onsite_usage_share'
forecasted_onsite_usage_share_col_id = 'forecasted_onsite_usage_share'
co2_mass_tons_col_id = 'co2_mass_tons'
load_factor_bin_col_id = 'load_factor_bin'
epa_gross_gen_col_id = 'gross_gen_mwh_EPA'
epa_heat_content_col_id = 'heat_content_mmbtu_EPA'
epa_operating_time_col_id = 'operating_time_hours_EPA'
eia_net_gen_col_id = 'net_gen_mwh_EIA'
eia_fuel_usage_col_id = 'fuel_usage_mmbtu_EIA'
max_cap_mw_col_id = 'max_cap_mw'


def epa_cems_data():
    con = DUCK.connect()
    epa_cems_query = f"""
    SELECT *
    FROM 's3://pudl.catalyst.coop/nightly/core_epacems__hourly_emissions.parquet'
    """
    epa_cems_df = con.execute(epa_cems_query).df()
    return epa_cems_df



def check_pudl_eia860():
    con = DUCK.connect()
    eia860_query = f"""
    SELECT *
    FROM 's3://pudl.catalyst.coop/nightly/out_eia__monthly_generators.parquet'
    """
    eia860_df = con.execute(eia860_query).df()
    return eia860_df

pudl_860_df = check_pudl_eia860()
pudl_860_df.to_csv('pudl_860_df.csv', index=False)
#%%
pudl_report_dates = pd.unique(pudl_860_df['report_date']).tolist()
pudl_860_newest = pudl_860_df[pudl_860_df['report_date'] == max(pudl_report_dates)]
pudl_860_newest.to_csv('pudl_860_newest.csv', index=False)

#%%


def read_eia860(eia860_file_name, eia860_sheet_name):
    
    ### Using download of most recent eia860 report to make sure we have the most up to date generator data

    # read in eia860 file
    eia860_plants  = pd.read_excel(eia860_file_name, sheet_name=eia860_sheet_name)
    
    # build complete plants data
    eia860_plants  = eia860_plants.rename(columns={
        'Plant Code': plant_id_eia_col_id,
        'Generator ID': generator_id_col_id,
        'State': state_col_id,
        'County': county_col_id,
        'Operating Year': operating_year_col_id,
        'Planned Retirement Year': planned_retirement_year_col_id,
        'Technology': technology_col_id,
        'Prime Mover': prime_mover_col_id,
        'Unit Code': emissions_unit_id_col_id,
        'Nameplate Capacity (MW)': nameplate_capacity_mw_col_id,
        'Minimum Load (MW)': minimum_load_mw_col_id,
        'Summer Capacity (MW)': max_summer_cap_mw_col_id,
        'Winter Capacity (MW)': max_winter_cap_mw_col_id})
    eia860_plants  = eia860_plants[[plant_id_eia_col_id, generator_id_col_id, emissions_unit_id_col_id, state_col_id, county_col_id, operating_year_col_id, planned_retirement_year_col_id, technology_col_id, prime_mover_col_id, nameplate_capacity_mw_col_id, minimum_load_mw_col_id, max_summer_cap_mw_col_id, max_winter_cap_mw_col_id]]
    
    # remove leading zeros from generator IDs
    eia860_plants[generator_id_col_id] = eia860_plants[generator_id_col_id].str.lstrip('0')
    
    # convert min load to numeric, replacing missing values with 0
    eia860_plants[minimum_load_mw_col_id] = pd.to_numeric(eia860_plants[minimum_load_mw_col_id], errors='coerce')

    # Convert capacity columns to numeric, replacing non-numeric values with NaN
    capacity_cols = [nameplate_capacity_mw_col_id, max_summer_cap_mw_col_id, max_winter_cap_mw_col_id]
    for col in capacity_cols:
        eia860_plants[col] = pd.to_numeric(eia860_plants[col], errors='coerce')

    # add max cap col, some gens have higher summer and winter caps than nameplate capacity
    eia860_plants[max_cap_mw_col_id] = eia860_plants[capacity_cols].max(axis=1)

    # build list of plant codes for query
    plant_codes     = pd.unique(eia860_plants[plant_id_eia_col_id]).tolist()
    plant_codes_str = ','.join(map(str, plant_codes))
    
    # return plants data and plant codes string for query
    return eia860_plants, plant_codes_str

def pudl_queries(plant_codes_str, start_year, end_year, eia860_plants):

    con = DUCK.connect()

    ### query eia923 generation data
    eia923_query = f"""
    SELECT *
    FROM 's3://pudl.catalyst.coop/nightly/core_eia923__monthly_generation_fuel.parquet'
    WHERE plant_id_eia IN ({plant_codes_str}) 
    """

    eia923_df = con.execute(eia923_query).df()
    eia923_df[date_col_id] = pd.to_datetime(eia923_df['report_date'])
    eia923_df[year_col_id] = eia923_df[date_col_id].dt.year
    eia923_df[month_col_id] = eia923_df[date_col_id].dt.month
    eia923_df = eia923_df[eia923_df[year_col_id] >= start_year]
    eia923_df = eia923_df[eia923_df[year_col_id] <= end_year]

    eia923_monthly_summary = eia923_df.groupby([plant_id_eia_col_id,  year_col_id, month_col_id]).agg({
        net_gen_mw_col_id : 'sum',
        fuel_consumed_for_electricity_mmbtu_col_id : 'sum'
    }).reset_index()

    eia923_monthly_summary.rename(columns={
        net_gen_mw_col_id : eia_net_gen_col_id,
        fuel_consumed_for_electricity_mmbtu_col_id : eia_fuel_usage_col_id
    }, inplace=True)

    ### query epaCEMS hourly emissions data
    epa_hourly_query = f"""
    SELECT *
    FROM 's3://pudl.catalyst.coop/nightly/core_epacems__hourly_emissions.parquet'
    WHERE plant_id_eia IN ({plant_codes_str}) AND year >= {start_year} AND year <= {end_year}
    """

    epa_hourly_df = con.execute(epa_hourly_query).df()
    epa_hourly_df = epa_hourly_df.dropna(subset=['gross_load_mw'])
    epa_hourly_df[datetime_utc_col_id] = pd.to_datetime(epa_hourly_df['operating_datetime_utc'])
    epa_hourly_df[date_col_id] = epa_hourly_df[datetime_utc_col_id].dt.date
    epa_hourly_df[year_col_id] = epa_hourly_df[datetime_utc_col_id].dt.year
    epa_hourly_df[month_col_id] = epa_hourly_df[datetime_utc_col_id].dt.month
    epa_hourly_df = epa_hourly_df[epa_hourly_df[year_col_id] >= start_year]
    epa_hourly_df = epa_hourly_df[epa_hourly_df[year_col_id] <= end_year]

    # check for plant IDs in eia860_plants that are not in epa_hourly_df
    epa_hourly_plants = pd.unique(epa_hourly_df[plant_id_eia_col_id]).tolist()
    eia860_plants = pd.unique(eia860_plants[plant_id_eia_col_id]).tolist()
    ERR_missing_from_epa_hourly = [plant for plant in eia860_plants if plant not in epa_hourly_plants]

    epa_monthly_summary = epa_hourly_df.groupby([plant_id_eia_col_id,  year_col_id, month_col_id]).agg({
        gross_load_mw_col_id: 'sum',
        heat_content_mmbtu_col_id: 'sum',
        operating_time_hours_col_id: 'mean'
    }).reset_index()

    epa_monthly_summary.rename(columns={
        gross_load_mw_col_id: epa_gross_gen_col_id,
        heat_content_mmbtu_col_id: epa_heat_content_col_id,
        operating_time_hours_col_id: epa_operating_time_col_id
    }, inplace=True)

    ### query subplant mapping data
    subplant_mapping_query = f"""
    SELECT *
    FROM 's3://pudl.catalyst.coop/nightly/core_epa__assn_eia_epacamd.parquet'
    WHERE plant_id_eia IN ({plant_codes_str}) and report_year >= {start_year - 1} 
    """

    subplant_mapping_df = con.execute(subplant_mapping_query).df()
    subplant_mapping_df = subplant_mapping_df[[plant_id_epa_col_id, emissions_unit_id_epa_col_id, generator_id_epa_col_id, plant_id_eia_col_id, generator_id_col_id]]
    subplant_mapping_df = subplant_mapping_df.drop_duplicates()

    # remove leading zeros from subplant mapping gen IDs
    subplant_mapping_df[generator_id_col_id] = subplant_mapping_df[generator_id_col_id].str.lstrip('0')

    return eia923_df, epa_hourly_df, subplant_mapping_df, eia923_monthly_summary, epa_monthly_summary, ERR_missing_from_epa_hourly

def Gross_to_Net_Conversion(epa_monthly_summary, epa_hourly_df, eia923_monthly_summary, eia_860_plants):

    ### calculate conversion factors to map EPA gross load to net gen
    ### look at monthly sums of each (net gen, gross load) from both datasets and assume difference is onsite usage (only if net gen < gross load)
    ### calculate average load factor for each plant by month
    ### linear regression fit of onsite usage as a function of load factor
    ### return these functions f(plant, lf) = onsite usage

    # 1. calculate monthly avg load factor for each PLANT (not unit) from EPA hourly + EIA 860
    epa_hourly_df[gross_load_mw_col_id] = epa_hourly_df[gross_load_mw_col_id] * epa_hourly_df[operating_time_hours_col_id]
    epa_hourly_df = epa_hourly_df[[plant_id_eia_col_id, emissions_unit_id_epa_col_id, year_col_id, month_col_id, gross_load_mw_col_id]]
    epa_averages = epa_hourly_df.groupby([plant_id_eia_col_id, year_col_id, month_col_id, emissions_unit_id_epa_col_id]).agg({
        gross_load_mw_col_id: 'mean'
    }).reset_index()
    epa_averages = epa_averages.groupby([plant_id_eia_col_id, year_col_id, month_col_id]).agg({
        gross_load_mw_col_id: 'sum'
    }).reset_index()
    
    eia_860_plant_summary = eia_860_plants.groupby([plant_id_eia_col_id]).agg({
        max_cap_mw_col_id: 'sum'
    }).reset_index()

    monthly_load_factors = pd.merge(epa_averages, eia_860_plant_summary, on=[plant_id_eia_col_id], how='left')
    monthly_load_factors[load_factor_col_id] = monthly_load_factors[gross_load_mw_col_id] / monthly_load_factors[max_cap_mw_col_id]

    # 2. calculate % difference between gross load and net gen for each plant by month
    epa_monthly_summary[epa_gross_gen_col_id] = epa_monthly_summary[epa_gross_gen_col_id] * epa_monthly_summary[epa_operating_time_col_id]
    epa_monthly_summary = epa_monthly_summary[[plant_id_eia_col_id, year_col_id, month_col_id, epa_gross_gen_col_id]]
    eia923_monthly_summary = eia923_monthly_summary[[plant_id_eia_col_id, year_col_id, month_col_id, eia_net_gen_col_id]]
    onsite_usage_df = pd.merge(epa_monthly_summary, eia923_monthly_summary, on=[plant_id_eia_col_id, year_col_id, month_col_id], how='left')
    onsite_usage_df[onsite_usage_share_col_id] = (onsite_usage_df[epa_gross_gen_col_id] - onsite_usage_df[eia_net_gen_col_id]) / onsite_usage_df[epa_gross_gen_col_id]

    # 3. merge with monthly load factors
    conversion_factors_df = pd.merge(monthly_load_factors, onsite_usage_df, on=[plant_id_eia_col_id, year_col_id, month_col_id], how='left')

    # 4. fit linear regression of onsite usage share as a function of load factor
    plant_fitted_onsite_gen = pd.DataFrame(columns=[plant_id_eia_col_id, 'm', 'b'])

    for plant in pd.unique(conversion_factors_df[plant_id_eia_col_id]):
        plant_conversion_factors_df = conversion_factors_df[conversion_factors_df[plant_id_eia_col_id] == plant]
        plant_conversion_factors_df = plant_conversion_factors_df[[year_col_id, month_col_id, load_factor_col_id, onsite_usage_share_col_id]]

        y = plant_conversion_factors_df[onsite_usage_share_col_id].values
        x = plant_conversion_factors_df[load_factor_col_id].values

        b, m = np.polyfit(x, y, 1)

        plant_fit_df = pd.DataFrame({plant_id_eia_col_id: [plant], 'm': [m], 'b': [b]})

        plant_fitted_onsite_gen = pd.concat([plant_fitted_onsite_gen, plant_fit_df], ignore_index=True)

    # conversion_factors_df = pd.merge(conversion_factors_df, plant_fitted_onsite_gen, on=[plant_id_eia_col_id], how='left')
    # conversion_factors_df[forecasted_onsite_usage_share_col_id] = conversion_factors_df['m'] * conversion_factors_df[load_factor_col_id] + conversion_factors_df['b']


    return plant_fitted_onsite_gen#, conversion_factors_df
   
def filter_on_eia923_epaCEMS_totals(epa_monthly_summary, eia923_monthly_summary, epa_over_eia_cutoff, eia_over_epa_cutoff):

    ### Flag plants where eia923 net gen is greater than epa gross gen or epa gross gen is more than 20% greater than eia923 net gen
    ### EPA gross load should be higher bc excludes onsite usage
    ### reasonable range for onsite usage is 5-15%, flag plants EPA gross load is MUCH higher than eia923 net gen
    ### epa_over_eia_cutoff = fraction above which EPA gross load is much higher than eia923 net gen, 1.2 means 20% greater will be flagged
    ### eia_over_epa_cutoff = fraction above which eia923 net gen is much higher than EPA gross load, 1 means if EIA greater than EPA, flag it

    # monthly to annual to filter out months with CEMS data but no 923 data, from looking at reports it looks like a couple gens have random missing data in certain months
    eia923_epaCEMS_monthly_summary_df = pd.merge(eia923_monthly_summary, epa_monthly_summary, on=[plant_id_eia_col_id, year_col_id, month_col_id], how='left')
    eia923_epaCEMS_monthly_summary_df = eia923_epaCEMS_monthly_summary_df.dropna(subset=[eia_net_gen_col_id, epa_gross_gen_col_id])
    # compare annual totals
    eia923_epaCEMS_annual_summary_df = eia923_epaCEMS_monthly_summary_df.groupby([plant_id_eia_col_id, year_col_id]).agg({
        eia_net_gen_col_id: 'sum',
        epa_gross_gen_col_id: 'sum'
    }).reset_index()

    # flag plants where eia923 net gen is greater than epa gross gen
    err_eia923_greater_than_epaCEMS = eia923_epaCEMS_annual_summary_df[eia923_epaCEMS_annual_summary_df[eia_net_gen_col_id] * eia_over_epa_cutoff > eia923_epaCEMS_annual_summary_df[epa_gross_gen_col_id]]
    ERR_eia923_greater_than_epaCEMS_plants = pd.unique(err_eia923_greater_than_epaCEMS[plant_id_eia_col_id]).tolist()
    
    # flag plants where epa gross gen is more than 20% greater than eia923 net gen
    err_epa_much_greater_than_eia923 = eia923_epaCEMS_annual_summary_df[eia923_epaCEMS_annual_summary_df[epa_gross_gen_col_id] > (eia923_epaCEMS_annual_summary_df[eia_net_gen_col_id] * epa_over_eia_cutoff)]
    ERR_epa_much_greater_than_eia923_plants = pd.unique(err_epa_much_greater_than_eia923[plant_id_eia_col_id]).tolist()

    # get list of plants with good data
    # good_plants = pd.unique(eia923_epaCEMS_annual_summary_df[plant_id_eia_col_id]).tolist()
    #### good_plants = [plant for plant in good_plants if plant not in err_eia923_greater_than_epaCEMS_plants and plant not in err_epa_much_greater_than_eia923_plants]
    
    return err_eia923_greater_than_epaCEMS_plants, err_epa_much_greater_than_eia923_plants, good_plants

def heat_rate_math(epa_hourly_data, eia860_plants, subplants_mapping, good_plants, ERR_missing_from_epa_hourly, ERR_eia923_greater_than_epaCEMS_plants, ERR_epa_much_greater_than_eia923_plants):
    
    ### Calculate high and low load factors and associated heat rates for each plant and emissions unit

    # filter out plant_IDs that aren't in EPA hourly CEMS data
    eia860_plants = eia860_plants[~eia860_plants[plant_id_eia_col_id].isin(ERR_missing_from_epa_hourly)]

    # if a plant_id generator_id combo shows up more than once in subplants_mapping, divide it's capacity by the number of times it shows up 
    # we are assuming that the individual EPA emissions units are each the same size
    repeated_gens = subplants_mapping.groupby([plant_id_eia_col_id, generator_id_col_id]).agg({
        emissions_unit_id_epa_col_id: 'count'
    }).reset_index()

    eia860_plants = pd.merge(eia860_plants, repeated_gens, on=[plant_id_eia_col_id, generator_id_col_id], how='left')
    eia860_plants.rename(columns={
        emissions_unit_id_epa_col_id: 'emissions_unit_count'
    }, inplace=True)
    eia860_plants[nameplate_capacity_mw_col_id] = eia860_plants[nameplate_capacity_mw_col_id] / eia860_plants['emissions_unit_count']
    eia860_plants[max_cap_mw_col_id] = eia860_plants[max_cap_mw_col_id] / eia860_plants['emissions_unit_count']
    eia860_plants[max_summer_cap_mw_col_id] = eia860_plants[max_summer_cap_mw_col_id] / eia860_plants['emissions_unit_count']
    eia860_plants[max_winter_cap_mw_col_id] = eia860_plants[max_winter_cap_mw_col_id] / eia860_plants['emissions_unit_count']
    eia860_plants[minimum_load_mw_col_id] = eia860_plants[minimum_load_mw_col_id] / eia860_plants['emissions_unit_count']
    eia860_plants = eia860_plants.drop(columns=['emissions_unit_count'])

    # merge eia860 plants with subplants_mapping
    eia860_plants_MAPPED = pd.merge(eia860_plants, subplants_mapping, on=[plant_id_eia_col_id, generator_id_col_id], how='left')
    
    # check for plants that have sub generators which are missing from subplants_mapping
    err_missing_from_subplants_mapping = eia860_plants_MAPPED[eia860_plants_MAPPED[emissions_unit_id_epa_col_id].isna()]
    err_missing_from_subplants_mapping = err_missing_from_subplants_mapping[[plant_id_eia_col_id, generator_id_col_id]]
    
    # groupby Summarize eia_860_plants_subplant_mapping by plant_id_eia and emissions_unit_id_epa
    eia860_plants_MAPPED = eia860_plants_MAPPED.groupby([plant_id_eia_col_id, emissions_unit_id_epa_col_id]).agg({
        operating_year_col_id: 'max',
        planned_retirement_year_col_id: 'max',
        nameplate_capacity_mw_col_id: 'sum',
        max_cap_mw_col_id: 'sum',
        max_summer_cap_mw_col_id: 'sum',
        max_winter_cap_mw_col_id: 'sum',
        minimum_load_mw_col_id: 'min',
        prime_mover_col_id: ", ".join,
        technology_col_id: " + ".join
    }).reset_index()
    
    # Update minimum load for plant/unit combos that have CT units in the original eia860_plants
    ct_units = eia860_plants[eia860_plants[prime_mover_col_id] == 'CT']
    ct_units_mapped = pd.merge(ct_units, subplants_mapping, on=[plant_id_eia_col_id, generator_id_col_id], how='inner')
    ct_min_load_mapping = ct_units_mapped.groupby([plant_id_eia_col_id, emissions_unit_id_epa_col_id])[minimum_load_mw_col_id].first()
    
    for idx, row in eia860_plants_MAPPED.iterrows():
        plant_id = row[plant_id_eia_col_id]
        emissions_unit_id = row[emissions_unit_id_epa_col_id]
        
        if (plant_id, emissions_unit_id) in ct_min_load_mapping.index:
            eia860_plants_MAPPED.loc[idx, minimum_load_mw_col_id] = ct_min_load_mapping[(plant_id, emissions_unit_id)]
    
    # shorten epa_hourly_data
    epa_hourly_data = epa_hourly_data[[plant_id_eia_col_id, plant_id_epa_col_id, emissions_unit_id_epa_col_id, datetime_utc_col_id, year_col_id, state_col_id, operating_time_hours_col_id, gross_load_mw_col_id, heat_content_mmbtu_col_id]]
    # merge epaCEMS data with eia860 plants
    hourly_plant_data = pd.merge(epa_hourly_data, eia860_plants_MAPPED, on=[plant_id_eia_col_id, emissions_unit_id_epa_col_id], how='left')
        
    # only keep plants in good_plants
    hourly_plant_data = hourly_plant_data[hourly_plant_data[plant_id_eia_col_id].isin(good_plants)]
    # check for missing nameplate capacity fomr eia860
    err_missing_from_eia860 = hourly_plant_data[hourly_plant_data[nameplate_capacity_mw_col_id].isna()]
    err_missing_from_eia860_plants = pd.unique(err_missing_from_eia860[plant_id_eia_col_id]).tolist()
    # drop NAs
    hourly_plant_data = hourly_plant_data.dropna(subset=[nameplate_capacity_mw_col_id])
    # only keep datapoints with loads greater than minimum load
    hourly_plant_data = hourly_plant_data[hourly_plant_data[gross_load_mw_col_id] > hourly_plant_data[minimum_load_mw_col_id]]
    # add heat rate calcs using max cap
    hourly_plant_data[heat_rate_mmbtu_per_mwh_col_id] = hourly_plant_data[heat_content_mmbtu_col_id] / (hourly_plant_data[gross_load_mw_col_id] * hourly_plant_data[operating_time_hours_col_id])
    hourly_plant_data[load_factor_col_id] = hourly_plant_data[gross_load_mw_col_id] / hourly_plant_data[max_cap_mw_col_id]
 
    # create NA dataset for heat rate and load factor and drop NAs
    err_bad_heat_rates = hourly_plant_data[hourly_plant_data[heat_rate_mmbtu_per_mwh_col_id].isna() | hourly_plant_data[load_factor_col_id].isna()]
    err_bad_heat_rates_plants = pd.unique(err_bad_heat_rates[plant_id_eia_col_id]).tolist()
    hourly_plant_data = hourly_plant_data.dropna(subset=[heat_rate_mmbtu_per_mwh_col_id, load_factor_col_id])
    # bin load factors into 6 bins per plant and emissions unit
    heat_rates_binned = hourly_plant_data.copy()
    heat_rates_binned["load_factor_bin"] = heat_rates_binned.groupby([plant_id_eia_col_id, emissions_unit_id_epa_col_id])[load_factor_col_id]\
              .transform(lambda x: pd.cut(x, bins=6, right = True, include_lowest = True))
    # summarize heat rates by load factor bin and emissions unit
    heat_rates_binned = heat_rates_binned.groupby([plant_id_eia_col_id, emissions_unit_id_epa_col_id, load_factor_bin_col_id]).agg({
        operating_year_col_id: 'max',
        planned_retirement_year_col_id: 'max',
        gross_load_mw_col_id: 'mean',
        nameplate_capacity_mw_col_id: 'mean',
        max_cap_mw_col_id: 'mean',
        max_summer_cap_mw_col_id: 'mean',
        max_winter_cap_mw_col_id: 'mean',
        minimum_load_mw_col_id: 'mean',
        prime_mover_col_id: "max",
        technology_col_id: "max",
        load_factor_col_id: 'mean',
        heat_rate_mmbtu_per_mwh_col_id: 'mean',
        datetime_utc_col_id: 'count'
    }).reset_index()

    heat_rates_binned['error'] = "NONE"

    # check for plants with unreasonably high load factors
    err_high_load_factors = heat_rates_binned[heat_rates_binned[load_factor_col_id] > 1.05]
    err_high_load_factors_plants = pd.unique(err_high_load_factors[plant_id_eia_col_id]).tolist()
    # drop plants with high load factors
    #### heat_rates_binned = heat_rates_binned[~heat_rates_binned[plant_id_eia_col_id].isin(err_high_load_factors_plants)]
    
    # add errors
    heat_rates_binned.loc[heat_rates_binned[plant_id_eia_col_id].isin(err_high_load_factors_plants), 'error'] = "HIGH_LOAD_FACTOR"
    heat_rates_binned.loc[heat_rates_binned[plant_id_eia_col_id].isin(err_eia923_greater_than_epaCEMS_plants), 'error'] = "EIA923_GREATER_THAN_EPACEMS"
    heat_rates_binned.loc[heat_rates_binned[plant_id_eia_col_id].isin(err_epa_much_greater_than_eia923_plants), 'error'] = "EPACEMS_MUCH_GREATER_THAN_EIA923"
    heat_rates_binned.loc[heat_rates_binned[plant_id_eia_col_id].isin(err_missing_from_eia860_plants), 'error'] = "MISSING_FROM_EIA860"
    heat_rates_binned.loc[heat_rates_binned[plant_id_eia_col_id].isin(err_bad_heat_rates_plants), 'error'] = "BAD_HEAT_RATES"
    heat_rates_binned.loc[heat_rates_binned[plant_id_eia_col_id].isin(err_missing_from_subplants_mapping), 'error'] = "MISSING_FROM_SUBPLANTS_MAPPING"
    heat_rates_binned.loc[heat_rates_binned[plant_id_eia_col_id].isin(err_missing_from_epa_hourly), 'error'] = "MISSING_FROM_EPACEMS_HOURLY"

    return hourly_plant_data, heat_rates_binned, err_missing_from_subplants_mapping, err_bad_heat_rates_plants, err_missing_from_eia860_plants, err_high_load_factors_plants

def output_results(heat_rates_binned):
    """
    Create a dataframe with min and max load factors and their associated heat rates
    for each plant_id_eia/emissions_unit_id_epa combination.
    """
    # First, get the min and max load factors for each plant/emissions unit
    min_max_load_factors = heat_rates_binned.groupby([plant_id_eia_col_id, emissions_unit_id_epa_col_id]).agg({
        load_factor_col_id: ['min', 'max'],
        operating_year_col_id: 'max',
        planned_retirement_year_col_id: 'max',
        max_cap_mw_col_id: 'mean',
        nameplate_capacity_mw_col_id: 'mean',
        max_summer_cap_mw_col_id: 'mean',
        max_winter_cap_mw_col_id: 'mean',
        minimum_load_mw_col_id: 'mean',
        prime_mover_col_id: 'max',
        technology_col_id: 'max',
        "error": 'max'
    }).reset_index()
    
    # Flatten the multi-level column names
    min_max_load_factors.columns = ['_'.join(col).strip() if col[1] else col[0] for col in min_max_load_factors.columns]
    
    # Rename columns for clarity
    min_max_load_factors = min_max_load_factors.rename(columns={
        f'{load_factor_col_id}_min': 'min_observed_load_factor',
        f'{load_factor_col_id}_max': 'max_observed_load_factor',
        f'{operating_year_col_id}_max': operating_year_col_id,
        f'{planned_retirement_year_col_id}_max': planned_retirement_year_col_id,
        f'{nameplate_capacity_mw_col_id}_mean': nameplate_capacity_mw_col_id,
        f'{max_cap_mw_col_id}_mean': max_cap_mw_col_id,
        f'{max_summer_cap_mw_col_id}_mean': max_summer_cap_mw_col_id,
        f'{max_winter_cap_mw_col_id}_mean': max_winter_cap_mw_col_id,
        f'{minimum_load_mw_col_id}_mean': minimum_load_mw_col_id,
        f'{prime_mover_col_id}_max': prime_mover_col_id,
        f'{technology_col_id}_max': technology_col_id,
        f'error_max': "error"
    })
    
    # Now find the heat rates associated with min and max load factors
    min_heat_rates = []
    max_heat_rates = []
    
    for _, row in min_max_load_factors.iterrows():
        plant_id = row[plant_id_eia_col_id]
        emissions_unit_id = row[emissions_unit_id_epa_col_id]
        min_lf = row['min_observed_load_factor']
        max_lf = row['max_observed_load_factor']
        
        # Get the subset of data for this plant/emissions unit
        plant_data = heat_rates_binned[
            (heat_rates_binned[plant_id_eia_col_id] == plant_id) & 
            (heat_rates_binned[emissions_unit_id_epa_col_id] == emissions_unit_id)
        ]
        
        # Find heat rate associated with min load factor
        min_lf_data = plant_data[plant_data[load_factor_col_id] == min_lf]
        min_heat_rate = min_lf_data[heat_rate_mmbtu_per_mwh_col_id].iloc[0] if len(min_lf_data) > 0 else np.nan
        
        # Find heat rate associated with max load factor
        max_lf_data = plant_data[plant_data[load_factor_col_id] == max_lf]
        max_heat_rate = max_lf_data[heat_rate_mmbtu_per_mwh_col_id].iloc[0] if len(max_lf_data) > 0 else np.nan
        
        min_heat_rates.append(min_heat_rate)
        max_heat_rates.append(max_heat_rate)
    
    # Add the associated heat rates to the dataframe
    min_max_load_factors['heat_rate_at_min_load_factor_mmbtu_per_mwh'] = min_heat_rates
    min_max_load_factors['heat_rate_at_max_load_factor_mmbtu_per_mwh'] = max_heat_rates

    # Sort by plant_id_eia and emissions_unit_id_epa
    min_max_load_factors = min_max_load_factors.sort_values([plant_id_eia_col_id, emissions_unit_id_epa_col_id])
    
    min_max_load_factors.to_csv('heat_rate_OUTPUTS.csv', index=False)

def output_bad_data(eia860_plants, err_missing_from_subplants_mapping, err_eia923_greater_than_epaCEMS_plants, err_epa_much_greater_than_eia923_plants, err_missing_from_eia860_plants, err_bad_heat_rates_plants, err_high_load_factors_plants, err_missing_from_epa_hourly):
    err_missing_from_subplants_mapping['missing_from_subplants_mapping'] = 1
    
    bad_plants = eia860_plants.copy()
    bad_plants = pd.merge(bad_plants, err_missing_from_subplants_mapping, on=[plant_id_eia_col_id, generator_id_col_id], how='left')

    bad_plants = bad_plants[bad_plants[plant_id_eia_col_id].isin(err_eia923_greater_than_epaCEMS_plants) | bad_plants[plant_id_eia_col_id].isin(err_epa_much_greater_than_eia923_plants) | bad_plants[plant_id_eia_col_id].isin(err_missing_from_eia860_plants) | bad_plants[plant_id_eia_col_id].isin(err_bad_heat_rates_plants) | bad_plants[plant_id_eia_col_id].isin(err_high_load_factors_plants) | bad_plants[plant_id_eia_col_id].isin(err_missing_from_epa_hourly) | bad_plants['missing_from_subplants_mapping'] == 1]

    # Create error type column using proper string concatenation
    error_types = []
    for _, row in bad_plants.iterrows():
        plant_id = row[plant_id_eia_col_id]
        error_list = []
        
        if plant_id in err_eia923_greater_than_epaCEMS_plants:
            error_list.append('eia923_greater_than_epaCEMS')
        if plant_id in err_epa_much_greater_than_eia923_plants:
            error_list.append('epa_much_greater_than_eia923')
        if plant_id in err_missing_from_eia860_plants:
            error_list.append('missing_from_eia860')
        if plant_id in err_bad_heat_rates_plants:
            error_list.append('bad_heat_rates')
        if plant_id in err_high_load_factors_plants:
            error_list.append('high_load_factors')
        if plant_id in err_missing_from_epa_hourly:
            error_list.append('missing_from_epa_hourly')
        if plant_id in err_missing_from_subplants_mapping:
            error_list.append('missing_from_subplants_mapping')
        error_types.append('; '.join(error_list))
    
    bad_plants = bad_plants.copy()
    bad_plants['error_type'] = error_types
    bad_plants.to_csv('bad_plants.csv', index=False)

#%%
# def main():
#     file_name_860   = "copy_of_3_1_Generator_Y2024.xlsx"
#     sheet_name_860  = "860_unit_list"
#     start_year = 2023
#     end_year = 2024
#     eia860_plants, plant_codes_str = read_eia860(file_name_860, sheet_name_860)
#     eia923_df, epa_hourly_df, subplant_mapping_df, eia923_annual_summary, epa_annual_summary = pudl_queries(plant_codes_str, start_year, end_year)
#     err_eia923_greater_than_epaCEMS_plants, err_epa_much_greater_than_eia923_plants, good_plants = filter_on_eia923_epaCEMS_totals(epa_annual_summary, eia923_annual_summary)
#     eia860_plants_MAPPED_raw, repeated_gens, epa_hourly_data, heat_rates_binned, err_bad_heat_rates_plants, err_missing_from_eia860_plants, err_high_load_factors_plants = heat_rate_math(epa_hourly_df, eia860_plants, subplant_mapping_df, good_plants)
#     output_results(heat_rates_binned)
#     output_bad_data(eia860_plants, err_eia923_greater_than_epaCEMS_plants, err_epa_much_greater_than_eia923_plants, err_missing_from_eia860_plants, err_bad_heat_rates_plants, err_high_load_factors_plants)

# if __name__ == "__main__":
#     main()


#%%
file_name_860   = "copy_of_3_1_Generator_Y2024.xlsx"
sheet_name_860  = "860_unit_list"
start_year = 2023
end_year = 2024
#%%
eia860_plants, plant_codes_str = read_eia860(file_name_860, sheet_name_860)
#%%
eia923_df, epa_hourly_df, subplant_mapping_df, eia923_annual_summary, epa_annual_summary, err_missing_from_epa_hourly = pudl_queries(plant_codes_str, start_year, end_year, eia860_plants)
#%%
plant_fitted_onsite_gen = Gross_to_Net_Conversion(epa_annual_summary, epa_hourly_df, eia923_annual_summary, eia860_plants)
#%% 
err_eia923_greater_than_epaCEMS_plants, err_epa_much_greater_than_eia923_plants, good_plants = filter_on_eia923_epaCEMS_totals(epa_annual_summary, eia923_annual_summary)
#%%
hourly_plant_data, heat_rates_binned, err_missing_from_subplants_mapping, err_bad_heat_rates_plants, err_missing_from_eia860_plants, err_high_load_factors_plants = heat_rate_math(epa_hourly_df, eia860_plants, subplant_mapping_df, good_plants, err_missing_from_epa_hourly, err_eia923_greater_than_epaCEMS_plants, err_epa_much_greater_than_eia923_plants)
#%%
output_results(heat_rates_binned)
#%%
output_bad_data(eia860_plants, err_missing_from_subplants_mapping, err_eia923_greater_than_epaCEMS_plants, err_epa_much_greater_than_eia923_plants, err_missing_from_eia860_plants, err_bad_heat_rates_plants, err_high_load_factors_plants, err_missing_from_epa_hourly)
