import os
import pandas as pd
import datetime
import calendar

def fill_missing_values(df):
    
    df.columns = df.columns.str.strip()
    if 'Identifier' in df.columns:
        df['Identifier'] = df['Identifier'].astype(str).str.strip()
    df_filled = df.copy()
    assistant_columns = [col for col in df.columns if col.startswith('Assistant_')]
    columns_to_fill = [col for col in df.columns if not col.startswith('Assistant_')]
    for identifier in df['Identifier'].dropna().unique():
        mask = df['Identifier'] == identifier
        if mask.sum() > 1:
            group_rows = df_filled[mask]
            first_row_with_data = group_rows.iloc[0]
            for column in columns_to_fill:
                for idx in group_rows.index:
                    if pd.isnull(df_filled.at[idx, column]) and not pd.isnull(first_row_with_data[column]):
                        df_filled.at[idx, column] = first_row_with_data[column]
    rows_to_process = df_filled.index
    for idx in rows_to_process:
        current_row = df_filled.iloc[idx]
        if not pd.isnull(current_row['Assistant_Full_name']) and current_row[columns_to_fill].isnull().any():
            search_range = 3
            for i in range(1, search_range + 1):
                if idx - i >= 0:
                    prev_row = df_filled.iloc[idx - i]
                    if not prev_row[columns_to_fill].isnull().all():
                        for column in columns_to_fill:
                            if pd.isnull(df_filled.at[idx, column]) and not pd.isnull(prev_row[column]):
                                df_filled.at[idx, column] = prev_row[column]
                        if pd.isnull(df_filled.at[idx, 'Identifier']) or df_filled.at[idx, 'Identifier'] != prev_row['Identifier']:
                            df_filled.at[idx, 'Identifier'] = prev_row['Identifier']
                        break
            if df_filled.iloc[idx][columns_to_fill].isnull().any():
                for i in range(1, search_range + 1):
                    if idx + i < len(df_filled):
                        next_row = df_filled.iloc[idx + i]
                        if not next_row[columns_to_fill].isnull().all():
                            for column in columns_to_fill:
                                if pd.isnull(df_filled.at[idx, column]) and not pd.isnull(next_row[column]):
                                    df_filled.at[idx, column] = next_row[column]
                            if pd.isnull(df_filled.at[idx, 'Identifier']) or df_filled.at[idx, 'Identifier'] != next_row['Identifier']:
                                df_filled.at[idx, 'Identifier'] = next_row['Identifier']
                            break
    for column in columns_to_fill:
        df_filled[column] = df_filled[column].ffill()
        df_filled[column] = df_filled[column].bfill()
    if 'Identifier' in df_filled.columns:
        df_filled['Identifier'] = df_filled['Identifier'].ffill()
        df_filled['Identifier'] = df_filled['Identifier'].bfill()
    
    return df_filled

def generate_metadata_chunk(df, institution_name, year):
    """Builds ONE metadata chunk (plain text) summarising the whole Excel file."""
    # One row per meeting (df is already filled, so the first row of each meeting has all the data)
    meetings = df.drop_duplicates(subset='Identifier').copy()
    meetings['full_name'] = meetings['full_name'].astype(str).str.strip()
    meetings['Position'] = meetings['Position'].astype(str).str.strip()
    meetings['Shape'] = meetings['Shape'].astype(str).str.strip()

    # Take only "YYYY-MM-DD HH:MM:SS" so the "-04" timezone suffix can't break parsing
    meetings['parsed_date'] = pd.to_datetime(
        meetings['date'].astype(str).str[:19], errors='coerce'
    )

    total_meetings = meetings['Identifier'].nunique()

    lines = []
    lines.append(f"METADATA SUMMARY: {institution_name} - Year {year}")
    lines.append(
        f"Total number of meetings held in {year} ({institution_name}): {total_meetings}. "
        f"Each meeting is counted once using its unique Identifier."
    )

    # --- Meetings per month ---
    lines.append(f"\nNumber of meetings held in each month of {year}:")
    month_counts = (
        meetings['parsed_date'].dt.month.value_counts()
        .reindex(range(1, 13), fill_value=0)
    )
    for month_num, count in month_counts.items():
        lines.append(f"- {calendar.month_name[month_num]} {year}: {count} meetings")

    # --- Meetings per meeting type (Shape) ---
    lines.append(f"\nNumber of meetings by type (Shape) in {year}:")
    for shape, count in meetings['Shape'].value_counts().items():
        lines.append(f"- {shape}: {count} meetings")

    return "\n".join(lines)

def generate_formatted_story(group):
    # Extract general meeting details (assume they are the same within a group)
    official_name = group['full_name'].iloc[0]
    position = group['Position'].iloc[0]
    date = group['date'].iloc[0]
    shape = group['Shape'].iloc[0]
    place = group['Place'].iloc[0]
    duration = group['Duration'].iloc[0]
    subjects_covered = group['Subjects_covered'].iloc[0]
    specification = group['Specification'].iloc[0]
    link = group['link'].iloc[0]

    # Extract assistants' details with all attributes
    assistants = group[['Assistant_Full_name', 'Assistant_Quality', 'Assistant_Works_for', 'Assistant_Represents']]
    assistant_details = []
    for _, row in assistants.iterrows():
        details = (f"{row['Assistant_Full_name']} "
                   f"({row['Assistant_Quality']}, working for {row['Assistant_Works_for']}, "
                   f"representing {row['Assistant_Represents']})")
        assistant_details.append(details)
    assistant_text = "\n".join(assistant_details)

    # Compile the formatted story
    story = (
        f"On {pd.to_datetime(date).strftime('%B %d, %Y')} at {pd.to_datetime(date).strftime('%I:%M %p')}, "
        f"a {shape.lower()} meeting was held at {place}. "
        f"This meeting was registered under the administration of {official_name}, {position}. "
        f"The meeting lasted {duration} and focused on: {subjects_covered}.\n\n"
        
        f"**Purpose:**\n{specification}\n\n"
        
        f"**Hosting Official:**\n{official_name} ({position})\n\n"
        
        f"**Participants:**\n"
        f"The following attendees were present:\n{assistant_text}\n\n"
        
        f"**Key Details:**\n"
        f"Meeting Identifier: {group['Identifier'].iloc[0]}\n"
        f"Duration: {duration}\n"
        f"Subjects Discussed: {subjects_covered}\n\n"
        f"Source Link: {link}\n"
    )
    return story

def generate_narratives():
    current_year = str(datetime.datetime.now().year)

    # Use f-string for proper interpolation
    output_dir = f"output/{current_year}/story_files"

    if not os.path.exists(f'output/{current_year}'):
        os.makedirs(f'output/{current_year}')

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    excel_files = [f for f in os.listdir(f'output/{current_year}/scraped_data')
                   if f.endswith(".xlsx") and current_year in f]

    if not excel_files:
        print("No Excel files for the current year found in the output directory.")
        return

    for file_name in excel_files:
        try:
            # Adjust this if necessary: ensure you're reading from the correct directory
            file_path = os.path.join("output", current_year, "scraped_data", file_name)
            df = pd.read_excel(file_path)

            df = fill_missing_values(df)

            base_name = os.path.splitext(file_name)[0]
            metadata_chunk = generate_metadata_chunk(df, base_name, current_year)

            formatted_stories = [
                generate_formatted_story(group)
                for _, group in df.groupby('Identifier', sort=True)
            ]
            output_file = os.path.join(output_dir, f"{base_name}.txt")

            with open(output_file, "w", encoding="utf-8") as f_out:
                # 1) Metadata chunk goes FIRST
                f_out.write(metadata_chunk + "\n\n---\n\n")
                # 2) Then one story per meeting
                for story in formatted_stories:
                    f_out.write(story + "\n\n---\n\n")

            print(f"Formatted stories have been saved to {output_file}.")
        except Exception as e:
            print(f"An error occurred while processing {file_path}: {e}")
