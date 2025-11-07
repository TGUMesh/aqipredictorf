"""Check dataset usage and verify results"""
import pandas as pd
import os

print("=" * 80)
print("DATASET VERIFICATION")
print("=" * 80)

# Check if data files exist
data_files = ['city_day.csv', 'city_hour.csv', 'station_day.csv', 'station_hour.csv', 'stations.csv']
for file in data_files:
    path = f'data/{file}'
    if os.path.exists(path):
        df = pd.read_csv(path)
        print(f"\n✓ {file}: {len(df)} rows")
        if 'City' in df.columns:
            print(f"  Cities: {df['City'].nunique()}")
            if 'Ahmedabad' in df['City'].values:
                ahmedabad_count = len(df[df['City'] == 'Ahmedabad'])
                print(f"  Ahmedabad records: {ahmedabad_count}")
        if 'Date' in df.columns:
            print(f"  Date range: {df['Date'].min()} to {df['Date'].max()}")
    else:
        print(f"\n✗ {file}: NOT FOUND")

# Check main.py to see what data it uses
print("\n" + "=" * 80)
print("CODE VERIFICATION")
print("=" * 80)

with open('main.py', 'r') as f:
    content = f.read()
    if "data/city_day.csv" in content:
        print("✓ main.py uses 'data/city_day.csv'")
    if "Ahmedabad" in content:
        print("✓ main.py targets Ahmedabad city")

with open('data_preprocessing.py', 'r') as f:
    content = f.read()
    if "data/city_day.csv" in content:
        print("✓ data_preprocessing.py uses 'data/city_day.csv'")

print("\n" + "=" * 80)
print("CHECKING ACTUAL DATA")
print("=" * 80)

df = pd.read_csv('data/city_day.csv')
print(f"Total records: {len(df)}")
print(f"Unique cities: {df['City'].nunique()}")
print(f"\nCities in dataset (first 10):")
print(df['City'].value_counts().head(10))

if 'Ahmedabad' in df['City'].values:
    ahmedabad_df = df[df['City'] == 'Ahmedabad'].copy()
    print(f"\n✓ Ahmedabad found: {len(ahmedabad_df)} records")
    print(f"  Date range: {ahmedabad_df['Date'].min()} to {ahmedabad_df['Date'].max()}")
    print(f"  Columns with data: {ahmedabad_df.notna().sum().sort_values(ascending=False).head(10).to_dict()}")
else:
    print("\n✗ Ahmedabad NOT found in dataset")
    print("  First available cities:", df['City'].unique()[:5].tolist())

