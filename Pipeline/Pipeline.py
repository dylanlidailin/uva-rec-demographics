import pandas as pd
import os
import numpy as np
from typing import List
import warnings

# ##############################################################################
#
# PART 1: MERGED SEMESTER DATA FUNCTIONS
#
# ##############################################################################

def read_and_merge_data(enrollment_path, sis_path, swipes_path, swipe_agg_path, output_name):
    """
    Reads enrollment, SIS, swipes (detail), and swipes aggregated data,
    cleans them, merges into one DataFrame, and saves to a CSV.
    
    This function creates the initial, large, merged file for a single semester.
    """
    print(f"\n--- Processing {output_name} ---")
    
    try:
        # --- Enrollment ---
        enrollment_df = pd.read_excel(enrollment_path)
        enrollment_df.dropna(how="all", inplace=True)
        print(f"Enrollment data loaded with {enrollment_df.shape[0]} rows.")

        # --- SIS ---
        sis_df = pd.read_csv(sis_path)
        sis_df.dropna(how="all", inplace=True)
        sis_df['University ID'] = pd.to_numeric(sis_df['University ID'], errors='coerce').astype('Int64')
        print(f"SIS data loaded with {sis_df.shape[0]} rows.")

        # Merge enrollment + SIS
        merged = pd.merge(enrollment_df, sis_df, on='University ID', how='left')
        print(f"Merged data has {merged.shape[0]} rows after merging SIS.")

        # --- Swipes (detail) ---
        swipes_df = pd.read_csv(swipes_path)
        swipes_df.dropna(how="all", inplace=True)
        
        # Standardize University ID column
        swipes_df.rename(columns={'IdNumbers': 'University ID'}, inplace=True)
        if 'GENDER_CV' in swipes_df.columns:
            swipes_df.drop(columns=['GENDER_CV'], inplace=True)
        
        swipes_df['University ID'] = (
            swipes_df['University ID']
            .astype(str)
            .str.replace('9-Digit Student ID: ', '', regex=False)
            .str.replace('Digit Student ID: ', '', regex=False)
            .str.replace(r'\D+', '', regex=True) # Clean all non-digits
        )
        swipes_df['University ID'] = pd.to_numeric(swipes_df['University ID'], errors='coerce').astype('Int64')
        swipes_df.dropna(subset=['University ID'], inplace=True) # Drop rows where ID is null
        print(f"Swipes detail data loaded with {swipes_df.shape[0]} rows.")

        # Merge swipes detail
        merged = merged.merge(swipes_df, on='University ID', how='left')

        # Columns to try to drop
        cols_to_drop = ['FACILITY_ID', 'Academic Level Term Start', 
                        'Academic Level Term End', 'MEMBERSHIP_TYPE']
        existing_cols = [col for col in cols_to_drop if col in merged.columns]
        if existing_cols:
            merged.drop(columns=existing_cols, inplace=True)

        print(f"Data after merging swipes detail has {merged.shape[0]} rows.")

        # --- Swipes aggregated ---
        swipe_agg_df = pd.read_csv(swipe_agg_path)
        swipe_agg_df.dropna(how="all", inplace=True)

        # Clean and convert University ID
        s = swipe_agg_df['IdNumbers'].astype(str)
        s = s.str.replace('9-Digit Student ID:', '', regex=False)
        s = s.str.replace(r'\D+', '', regex=True)
        swipe_agg_df['IdNumbers'] = pd.to_numeric(s, errors='coerce').astype('Int64')
        swipe_agg_df.dropna(subset=['IdNumbers'], inplace=True) # Drop rows where ID is null
        
        # Rename the IdNumbers column to University ID for merging
        swipe_agg_df.rename(columns={'IdNumbers': 'University ID'}, inplace=True)
        print(f"Swipes aggregated data loaded with {swipe_agg_df.shape[0]} rows.")

        # Merge aggregated swipes
        merged = merged.merge(swipe_agg_df, on='University ID', how='left')
        print(f"Data after merging aggregated swipes has {merged.shape[0]} rows.")

        # --- Save ---
        os.makedirs(os.path.dirname(output_name), exist_ok=True)
        merged.to_csv(f'{output_name}.csv', index=False)
        print(f"✅ Data merged and saved to '{output_name}.csv'.")
        return merged
    
    except FileNotFoundError as e:
        print(f"ERROR: File not found during merge process for {output_name}. {e}")
        return None
    except Exception as e:
        print(f"ERROR: An unexpected error occurred for {output_name}. {e}")
        return None

def process_demographics_df(
    merged_df: pd.DataFrame,
    term_label: str,                 # e.g., "F2024", "S2025"
    out_dir: str = "../BI",
    two_digit_year_cutoff: int = 25  # 2‑digit years > cutoff → 1900s else 2000s
) -> pd.DataFrame:
    """
    Given a merged term DataFrame, add demographic fields (Ethnicity, Age)
    and export smaller demographic reports.
    """
    if merged_df is None:
        print(f"Skipping demographics for {term_label} due to previous error.")
        return None
        
    print(f"\n--- Processing Demographics for {term_label} ---")
    df = merged_df.copy()
    os.makedirs(out_dir, exist_ok=True)

    # --- Ethnicity flags -> single 'Ethnicity' ---
    ethnicity_flags_columns = [
        'Ethnic Asian Flag','Ethnic African American Flag','Ethnic Hawaii Pacific Flag',
        'Ethnic Not Specified Flag','Ethnic Native American Flag','Ethnic Hispanic Flag','Ethnic White Flag'
    ]
    ethnicity_map = {
        'Ethnic Asian Flag': 'Asian',
        'Ethnic African American Flag': 'African American',
        'Ethnic Hawaii Pacific Flag': 'Hawaii Pacific Islander',
        'Ethnic Not Specified Flag': 'Not Specified',
        'Ethnic Native American Flag': 'Native American',
        'Ethnic Hispanic Flag': 'Hispanic',
        'Ethnic White Flag': 'White'
    }
    existing_eth_cols = [c for c in ethnicity_flags_columns if c in df.columns]
    
    if existing_eth_cols:
        # Suppress FutureWarning about downcasting
        with warnings.catch_warnings():
            warnings.simplefilter(action='ignore', category=FutureWarning)
            numeric_flag = df[existing_eth_cols].replace({'Y': 1, 'N': 0}).fillna(0)
            
        df['ethnic_raw'] = numeric_flag.idxmax(axis=1)
        # Handle rows where all flags are 0/N/NaN
        all_zeros = (numeric_flag.sum(axis=1) == 0)
        df['Ethnicity'] = df['ethnic_raw'].map(ethnicity_map)
        df.loc[all_zeros, 'Ethnicity'] = 'Not Specified'
        df.drop(columns=[*existing_eth_cols, 'ethnic_raw'], inplace=True, errors='ignore')

    # --- Drop duplicated suffix columns; rename the *_x to canonical names ---
    drop_cols = ['Academic Career_y','Academic Program Desc_y','GENDER_TEXT_y',
                 'MEMBERSHIP_TYPE_y', 'Semester_y', 'FACILITY_NAME_y']
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True, errors='ignore')

    rename_map = {
        'Academic Career_x': 'Academic Career',
        'Academic Program Desc_x': 'Academic Program Desc',
        'GENDER_TEXT_x': 'Gender Text',
        'MEMBERSHIP_TYPE_x': 'Membership Type',
        'Semester_x': 'Semester',
        'FACILITY_NAME_x': 'FACILITY_NAME'
    }
    df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns}, inplace=True)

    # --- Birth Date -> Birthdate & Age ---
    if 'Birth Date' in df.columns:
        birth_raw = df['Birth Date'].astype(str).str.strip()
        parts = birth_raw.str.split('/', expand=True)
        if parts.shape[1] >= 3:
            # Take only the first 3 parts (month, day, year)
            parts = parts.iloc[:, :3]
            parts.columns = ['month', 'day', 'year']
            parts = parts.apply(pd.to_numeric, errors='coerce')

            two_digit_mask = parts['year'].between(0, 99, inclusive='both')
            full_year = parts['year'].copy()
            if two_digit_mask.any():
                full_year[two_digit_mask] = np.where(
                    full_year[two_digit_mask] > two_digit_year_cutoff,
                    1900 + full_year[two_digit_mask],
                    2000 + full_year[two_digit_mask]
                )

            df['Birthdate'] = pd.to_datetime(
                dict(year=full_year, month=parts['month'], day=parts['day']),
                errors='coerce'
            )
            df['Age'] = ((pd.Timestamp('now') - df['Birthdate']).dt.days // 365).astype('Int64')

    # --- Exports ---
    merged_out = os.path.join(out_dir, f"merged_{term_label}.csv")
    df.to_csv(merged_out, index=False)

    # Save smaller demographic files
    if 'Age' in df.columns and 'University ID' in df.columns:
        df[['University ID', 'Age']].to_csv(os.path.join(out_dir, f"age_{term_label}.csv"), index=False)
    if 'Gender Text' in df.columns:
        df['Gender Text'].value_counts(normalize=True).to_csv(os.path.join(out_dir, f"gender_{term_label}.csv"))
    
    onoff_col = next((c for c in ['On/Off Grounds Filter', 'On/Off Grounds'] if c in df.columns), None)
    if onoff_col:
        df[onoff_col].value_counts().to_csv(os.path.join(out_dir, f"on_off_{term_label}.csv"))
    if 'Ethnicity' in df.columns:
        df['Ethnicity'].value_counts(normalize=True).to_csv(os.path.join(out_dir, f"ethnic_{term_label}.csv"))

    print(f"✅ Demographics processed and saved for {term_label} in {out_dir}")
    return df

# ##############################################################################
#
# PART 2: SPECIALIZED DATA FUNCTIONS (from Student_prop.ipynb)
#
# ##############################################################################

def load_and_process_data(data, output_filename, semester_label):
    """
    Loads raw swipe data, processes it for time-series analysis (Date, Hour, etc.),
    and saves it to a 'Time_*.csv' file.
    """
    print(f"\n--- Processing Time File: {output_filename} ---")
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_filename), exist_ok=True)
    df = data.copy()

    # 1) Clean 'IdNumbers' column by removing prefix
    s = df["IdNumbers"].astype(str).str.replace("9-Digit Student ID: ", "", regex=False)
    s = s.str.replace(r'\D+', '', regex=True)
    df["IdNumbers"] = pd.to_numeric(s, errors='coerce').astype('Int64')
    df.dropna(subset=['IdNumbers'], inplace=True)
    
    # 2) Drop unnecessary columns
    cols_to_drop = ["GENDER_CV", "FACILITY_ID"]
    df = df.drop(columns=[col for col in cols_to_drop if col in df.columns])

    # 3) Convert 'SWIPE_TIMESTAMP' to datetime type
    df["SWIPE_TIMESTAMP"] = pd.to_datetime(df["SWIPE_TIMESTAMP"], format="%m/%d/%y %H:%M", errors='coerce')

    # 4) Generate Power BI friendly time fields
    df["Date"]    = df["SWIPE_TIMESTAMP"].dt.date
    df["Month"]   = df["SWIPE_TIMESTAMP"].dt.to_period("M").astype(str)
    df["Hour"]    = df["SWIPE_TIMESTAMP"].dt.hour
    df["Weekday"] = df["SWIPE_TIMESTAMP"].dt.day_name()

    # 5) Create a new column that counts total swipes per person
    df["SwipeCount"] = df.groupby("IdNumbers")["IdNumbers"].transform("count")

    # 6) Calculate the distribution of swipes for each gym per person
    gym_distribution = (
        df.groupby("IdNumbers")["FACILITY_NAME"]
        .value_counts()
        .unstack(fill_value=0)
        .to_dict("index")
    )
    df["GymDistribution"] = df["IdNumbers"].map(gym_distribution)
    
    # 7) Add semester label
    df['Semester'] = semester_label

    # 8) Store the output as a csv file
    df.to_csv(output_filename, index=False)
    print(f"✅ Processed data saved to {output_filename}")

def visit_sum(roster, swipes_path, semester, output_path):
    """
    Generates a visit summary report by academic program based on an enrollment roster
    and a master swipes file.
    """
    print(f"\n--- Processing Visit Summary: {output_path} ---")
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # 1. Read swipe data
    try:
        swipes = pd.read_csv(swipes_path)
    except FileNotFoundError:
        print(f"ERROR: Master swipes file not found at {swipes_path}. Skipping visit summary for {semester}.")
        return
    except Exception as e:
        print(f"ERROR: Could not read {swipes_path}. {e}. Skipping visit summary for {semester}.")
        return
        
    # 2. Filter swipes for the specified semester
    swipes = swipes[swipes["Semester"] == semester]
    
    # 3. Standardize University IDs to 9-digit strings (on both roster and swipes)
    roster["University ID"] = roster["University ID"].astype(str).str.zfill(9)
    swipes["IdNumbers"]     = swipes["IdNumbers"].astype(str).str.zfill(9)

    # 4. Flag each student in the roster as 'Visited' or 'Not Visited'
    visited_ids = set(swipes["IdNumbers"])
    roster["VisitedFlag"]    = roster["University ID"].isin(visited_ids).astype(int)
    roster["NotVisitedFlag"] = 1 - roster["VisitedFlag"]

    # 5. Aggregate visit flags by Academic Program
    summary = (
         roster.groupby("Academic Program Desc")
         .agg(TotalStudents   = ("University ID", "count"),
              VisitedCount    = ("VisitedFlag", "sum"),
              NotVisitedCount = ("NotVisitedFlag", "sum"))
         .reset_index()
    )
    summary["VisitedRate"] = summary["VisitedCount"] / summary["TotalStudents"]

    # 6. Save the summary
    summary.to_csv(output_path, index=False)
    print(f"✅ Visit summary saved to {output_path}")

# ##############################################################################
#
# PART 3: FINAL COMBINATION FUNCTION (from Student_prop.ipynb)
#
# ##############################################################################

def combine_files(file_map, output_filename, bi_dir, read_csv_options=None):
    """
    Generic function to combine multiple CSVs from a map into a single master CSV.
    It adds a 'Semester' column based on the map's keys.
    """
    if read_csv_options is None:
        read_csv_options = {}
        
    print(f"\n--- Combining files for: {output_filename} ---")
    dfs = []
    for semester, file_path in file_map.items():
        full_path = os.path.join(bi_dir, file_path)
        if os.path.exists(full_path):
            print(f"Loading: {full_path}")
            try:
                df = pd.read_csv(full_path, **read_csv_options)
                df['Semester'] = semester  # Add/overwrite the Semester column
                dfs.append(df)
            except Exception as e:
                print(f"ERROR: Could not read {full_path}. {e}. Skipping this file.")
        else:
            print(f"WARNING: File not found, skipping: {full_path}")

    if dfs:
        all_data = pd.concat(dfs, ignore_index=True)
        output_path = os.path.join(bi_dir, output_filename)
        all_data.to_csv(output_path, index=False)
        print(f"✅ Created '{output_filename}' with {all_data.shape[0]} total rows.")
    else:
        print(f"⚠️ No files found to combine for '{output_filename}'.")

# ##############################################################################
#
# PART 4: MAIN EXECUTION PIPELINE
#
# ##############################################################################

def main():
    """
    Execute the full, end-to-end data processing pipeline.
    """
    print("--- 1. Starting Master Data Pipeline ---")
    
    # --- 2. Define Base Directories ---
    BASE_DIR = ".."
    BI_DIR = os.path.join(BASE_DIR, "BI")
    
    # --- 3. Create All Output Directories ---
    print("\nCreating output directories...")
    os.makedirs(os.path.join(BI_DIR, "F2023"), exist_ok=True)
    os.makedirs(os.path.join(BI_DIR, "F2024"), exist_ok=True)
    os.makedirs(os.path.join(BI_DIR, "S2024"), exist_ok=True)
    os.makedirs(os.path.join(BI_DIR, "S2025"), exist_ok=True)

    # --- 4. Run PHASE 1: Merging & Demographics ---
    print("\n--- PHASE 1: Processing Merged Semester Data ---")
    
    # Process Fall 2023
    merged_F2023_df = read_and_merge_data(
        enrollment_path='../enrollment/Fall2023_Enrollment.xlsx',
        sis_path='../sis/Fall2023_SIS.csv',
        swipes_path='../swipes/EVERYDistinctSwipe_Fall2023.csv',
        swipe_agg_path='../swipes_agg/Fall2023_DistinctSwipesAGGSEMESTER.csv',
        output_name='../BI/F2023/merged_F2023'
    )
    merged_F2023_df = process_demographics_df(merged_F2023_df, "F2023", "../BI/F2023")

    # Process Fall 2024
    merged_F2024_df = read_and_merge_data(
        enrollment_path='../enrollment/Fall2024_Enrollment.xlsx',
        sis_path='../sis/Fall2024_SIS.csv',
        swipes_path='../swipes/EVERYDistinctSwipe_Fall2024.csv',
        swipe_agg_path='../swipes_agg/Fall2024DistinctSwipesbyByFacility_AGGSEMESTER.csv',
        output_name='../BI/F2024/merged_F2024'
    )
    merged_F2024_df = process_demographics_df(merged_F2024_df, "F2024", "../BI/F2024")

    # Process Spring 2024
    merged_S2024_df = read_and_merge_data(
        enrollment_path='../enrollment/Spring2024_Enrollment.xlsx',
        sis_path='../sis/Spring2024_SIS.csv',
        swipes_path='../swipes/EVERYDistinctSwipe_Spring2024.csv',
        swipe_agg_path='../swipes_agg/Spring2024DistinctSwipesbyByFacility_AGGSEMESTER.csv',
        output_name='../BI/S2024/merged_S2024'
    )
    merged_S2024_df = process_demographics_df(merged_S2024_df, "S2024", "../BI/S2024")

    # --- 5. Run PHASE 1b: Pruning Merged Files ---
    print("\n--- PHASE 1b: Pruning Merged Files to Common Columns ---")
    
    valid_dfs = [df for df in [merged_F2023_df, merged_F2024_df, merged_S2024_df] if df is not None]
    
    if len(valid_dfs) > 1:
        common_columns = set.intersection(*[set(df.columns) for df in valid_dfs])
        print(f"Found {len(common_columns)} common columns.")
        
        # Prune, add 'Semester' column, and save final versions
        if merged_F2023_df is not None:
            merged_F2023_df = merged_F2023_df[list(common_columns)]
            merged_F2023_df.dropna(how="all", inplace=True)
            merged_F2023_df['Semester'] = 'F2023'
            merged_F2023_df.to_csv('../BI/F2023/merged_F2023.csv', index=False)
            print("Saved final pruned 'merged_F2023.csv'")

        if merged_F2024_df is not None:
            merged_F2024_df = merged_F2024_df[list(common_columns)]
            merged_F2024_df.dropna(how="all", inplace=True)
            merged_F2024_df['Semester'] = 'F2024'
            merged_F2024_df.to_csv('../BI/F2024/merged_F2024.csv', index=False)
            print("Saved final pruned 'merged_F2024.csv'")
        
        if merged_S2024_df is not None:
            merged_S2024_df = merged_S2024_df[list(common_columns)]
            merged_S2024_df.dropna(how="all", inplace=True)
            merged_S2024_df['Semester'] = 'S2024'
            merged_S2024_df.to_csv('../BI/S2024/merged_S2024.csv', index=False)
            print("Saved final pruned 'merged_S2024.csv'")
    else:
        print("Not enough valid DataFrames to find common columns. Skipping pruning.")


    # --- 6. Run PHASE 2: Specialized Data Generation ---
    print("\n--- PHASE 2: Processing Specialized Data (Time & Visit Summaries) ---")
    
    # Process Time Files
    try:
        load_and_process_data(pd.read_csv('../swipes/EVERYDistinctSwipe_Fall2023.csv'), '../BI/F2023/Time_F2023.csv', 'F2023')
        load_and_process_data(pd.read_csv('../swipes/EVERYDistinctSwipe_Fall2024.csv'), '../BI/F2024/Time_F2024.csv', 'F2024')
        load_and_process_data(pd.read_csv('../swipes/EVERYDistinctSwipe_Spring2024.csv'), '../BI/S2024/Time_S2024.csv', 'S2024')
        load_and_process_data(pd.read_csv('../swipes/EVERYDistinctSwipe_Spring2025.csv'), '../BI/S2025/Time_S2025.csv', 'S2025')
    except FileNotFoundError as e:
        print(f"WARNING: Could not load raw swipe data for Time files. Skipping. Error: {e}")
    except Exception as e:
        print(f"An error occurred during Time file processing: {e}")

    # Process Visit Summary Files
    try:
        swipes_file_for_visits = "../Data/flawless_merge_cleaned (1).csv"
        visit_sum(pd.read_excel('../enrollment/Fall2023_Enrollment.xlsx'), swipes_file_for_visits, "Fall 2023", "../BI/F2023/Visit_Summary_F2023.csv")
        visit_sum(pd.read_excel('../enrollment/Fall2024_Enrollment.xlsx'), swipes_file_for_visits, "Fall 2024", "../BI/F2024/Visit_Summary_f2024.csv")
        visit_sum(pd.read_excel('../enrollment/Spring2024_Enrollment.xlsx'), swipes_file_for_visits, "Spring 2024", "../BI/S2024/Visit_Summary_s2024.csv")
    except FileNotFoundError as e:
        print(f"WARNING: Could not load enrollment data for Visit Summaries. Skipping. Error: {e}")
    except Exception as e:
        print(f"An error occurred during Visit Summary processing: {e}")

    # --- 7. Run PHASE 3: Final Combination ---
    print("\n--- PHASE 3: Combining All Processed Datasets ---")

    # 7.1 Combine MERGED (Demographics) data
    merged_files_map = {
        'F2023': 'F2023/merged_F2023.csv',
        'F2024': 'F2024/merged_F2024.csv',
        'S2024': 'S2024/merged_S2024.csv'
    }
    combine_files(merged_files_map, 'All_Semesters_Merged.csv', BI_DIR, read_csv_options={'low_memory': False})

    # 7.2 Combine TIME (Swipes) data
    time_files_map = {
        'F2023': 'F2023/Time_F2023.csv',
        'F2024': 'F2024/Time_F2024.csv',
        'S2024': 'S2024/Time_S2024.csv',
        'S2025': 'S2025/Time_S2025.csv' # Include S2025
    }
    combine_files(time_files_map, 'All_Semesters_Time.csv', BI_DIR)

    # 7.3 Combine VISIT SUMMARY (College) data
    visit_files_map = {
        'F2023': 'F2023/Visit_Summary_F2023.csv',
        'F2024': 'F2024/Visit_Summary_f2024.csv', # Using lowercase 'f'
        'S2024': 'S2024/Visit_Summary_s2024.csv' # Using lowercase 's'
    }
    combine_files(visit_files_map, 'All_Semesters_Visit_Summary.csv', BI_DIR)

    print("\n--- Master Data Pipeline Completed Successfully! ---")
    print(f"Final files are located in: {os.path.abspath(BI_DIR)}")

if __name__ == "__main__":
    main()