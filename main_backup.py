from faker import Faker
import polars as pl
import pandas as pd
import duckdb
import random
import time
from tqdm import tqdm
import os
from concurrent.futures import ProcessPoolExecutor
import multiprocessing


def _generate_salary_chunk(n):
    from faker import Faker
    import random
    fake = Faker()
    return [
        {
            'id':      fake.uuid4(),
            'name':    fake.name(),
            'age':     random.randint(18, 80),
            'email':   fake.email(),
            'salary':  round(random.uniform(30000, 150000), 2),
            'gender':  fake.random_element(elements=("Male", "Female")),
            'country': fake.country(),
        }
        for _ in tqdm(range(n), desc="Generating salary data")
    ]


def _generate_sales_chunk(n):
    from faker import Faker
    import random
    fake = Faker()
    return [
        {
            'sale_id':        fake.uuid4(),
            'product':        fake.word(),
            'quantity':       random.randint(1, 20),
            'price':          round(random.uniform(10, 500), 2),
            'sale_date':      str(fake.date_this_decade()),
            'customer_id':    fake.uuid4(),
            'payment_method': fake.random_element(elements=("Credit Card", "PayPal", "Bank Transfer", "Cash")),
            'city':           fake.city(),
            'country':        fake.country(),
            'region':         fake.state(),
            'sales_amount':   round(random.uniform(10, 10000), 2),
        }
        for _ in tqdm(range(n), desc="Generating sales data")
    ]

AGE_GROUP_ORDER = ["18-29", "30-39", "40-49", "50-59", "60+"]

def mainmenu():
    while True:
        print("""Main Menu:
1. Generate Salary Data
2. Generate Sales Data
3. Read Salary CSV and Compare Performance
4. Read Sales CSV and Compare Performance
5. Visualize Salary
6. Visualize Sales
7. Create DuckDB Database
8. Delete CSV Files
9. Delete DuckDB Databases
10. Visualize DuckDB (CSV vs DuckDB DB)
14. Exit""")
        data_type = input("Please select an option (1-14): ")
        if data_type == "1":
            print("Generating salary data...")
            generate_data()
        elif data_type == "2":
            print("Generating sales data...")
            generate_sales_data()
        elif data_type == "3":
            print("Reading SalaryCSV files and comparing performance...")
            polars_time, pandas_time, duckdb_time = read_the_csv("1")
            compare_performance(polars_time, pandas_time, duckdb_time)
        elif data_type == "4":
            print("Reading Sales CSV files and comparing performance...")
            polars_time, pandas_time, duckdb_time = read_the_csv("2")
            compare_performance(polars_time, pandas_time, duckdb_time)
        elif data_type == "5":
            print("Visualizing salary data...")
            polars_viz_time1, polars_viz_time2= visualiize_data_Polars("1")
            pandas_viz_time1, pandas_viz_time2= visualiize_data_Pandas("1")
            duckdb_viz_time1, duckdb_viz_time2= visualize_data_DuckDb("1")
            compare_visualization_performance(polars_viz_time1 + polars_viz_time2, pandas_viz_time1 + pandas_viz_time2, duckdb_viz_time1 + duckdb_viz_time2)
        elif data_type == "6":
            print("Visualizing sales data...")
            polars_viz_time1, polars_viz_time2= visualiize_data_Polars("2")
            pandas_viz_time1, pandas_viz_time2= visualiize_data_Pandas("2")
            duckdb_viz_time1, duckdb_viz_time2= visualize_data_DuckDb("2")
            compare_visualization_performance(polars_viz_time1 + polars_viz_time2, pandas_viz_time1 + pandas_viz_time2, duckdb_viz_time1 + duckdb_viz_time2)
        elif data_type == "7":     
            if os.path.exists("salary_sample_data_large.csv") and os.path.exists("sales_data_large.csv"): 
                print("Creating DuckDB databases...")      
                create_sql_db("salary_sample_data_large.csv")
                create_sql_db("sales_data_large.csv")
            else:
                print("CSV files not found. Please generate the data first.")
        elif data_type == "8":
            print("Deleting CSV files...")
            delete_csv_files()
        elif data_type == "9":
            print("Deleting DuckDB databases...")
            delete_duckdb_databases()
        elif data_type == "10":
            print("Visualize DuckDB: CSV vs DuckDB DB...")
            run_duckdb_source_comparison()
        elif data_type == "14":
            print("Exiting the program. Goodbye!")
            print("😊   👋")
            break                     

def run_duckdb_source_comparison():
    dataset_type = input("Select dataset for DuckDB visualization comparison (1=Salary, 2=Sales): ").strip()
    if dataset_type not in {"1", "2"}:
        print("Invalid selection. Please choose 1 or 2.")
        return

    print("a. Visualize using read_csv_auto(...)")
    csv_viz_time1, csv_viz_time2 = visualize_data_DuckDb(dataset_type)
    csv_total = csv_viz_time1 + csv_viz_time2

    print("\nb. Visualize using DuckDB database file")
    db_times = visualize_duckdb(dataset_type)
    if not db_times:
        return

    db_viz_time1, db_viz_time2 = db_times
    db_total = db_viz_time1 + db_viz_time2

    print("\n" + "=" * 50)
    print("DuckDB Source Visualization Comparison:")
    print("=" * 50)
    print(f"DuckDB via CSV: {csv_total:.2f} seconds")
    print(f"DuckDB via DB : {db_total:.2f} seconds")

    if csv_total < db_total:
        print(f"\nCSV source is faster by {db_total - csv_total:.2f} seconds")
    elif db_total < csv_total:
        print(f"\nDuckDB DB source is faster by {csv_total - db_total:.2f} seconds")
    else:
        print("\nBoth sources have the same visualization time.")
    print("=" * 50)

def generate_data():
    print("Hello from polardataanalyzer!")
    if os.path.exists("salary_sample_data_large.csv"):
        print("salary_sample_data_large.csv already exists. Skipping data generation.")
    else:
        print("Generating salary data...")
        workers = multiprocessing.cpu_count()
        chunk = 1_000_000 // workers
        sizes = [chunk] * workers
        sizes[-1] += 1_000_000 - sum(sizes)  # handle remainder

        print(f"Using {workers} processes...")
        with ProcessPoolExecutor(max_workers=workers) as executor:
            chunks = list(tqdm(executor.map(_generate_salary_chunk, sizes), total=workers, desc="Generating data"))

        rows = [row for chunk in chunks for row in chunk]
        df_temp = pl.from_dicts(rows)
        df_temp.write_csv("salary_sample_data_large.csv")
        print('Generated salary_sample_data_large.csv with 1 million rows.')

def generate_sales_data():
    if os.path.exists("sales_data_large.csv"):
        print("sales_data_large.csv already exists. Skipping data generation.")
        return

    print("Generating sales data...")
    workers = multiprocessing.cpu_count()
    chunk = 1_000_000 // workers
    sizes = [chunk] * workers
    sizes[-1] += 1_000_000 - sum(sizes)  # handle remainder

    print(f"Using {workers} processes...")
    with ProcessPoolExecutor(max_workers=workers) as executor:
        chunks = list(tqdm(executor.map(_generate_sales_chunk, sizes), total=workers, desc="Generating data"))

    rows = [row for chunk in chunks for row in chunk]
    df_sales = pl.from_dicts(rows)
    df_sales.write_csv("sales_data_large.csv")
    print('Generated sales_data_large.csv with 1 million rows.')

def create_sql_db(file:str):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, file)
    db_file = file.replace(".csv", ".duckdb")
    db_path = os.path.join(script_dir, db_file)
    con = duckdb.connect(db_path)
    if file == "salary_sample_data_large.csv":
        con.execute(f"CREATE TABLE IF NOT EXISTS salary_data AS SELECT * FROM read_csv_auto('{csv_path}')")
    elif file == "sales_data_large.csv":
        con.execute(f"CREATE TABLE IF NOT EXISTS sales_data AS SELECT * FROM read_csv_auto('{csv_path}')")
    con.close()
    print(f"Created DuckDB database '{db_file}' and loaded data.")

def read_the_csv(mytype:str):
    #Polars
    print("Reading CSV with Polars...")
    start_time = time.time()
    if mytype == "1":
        df_polars = pl.read_csv("salary_sample_data_large.csv")
    elif mytype == "2":
        df_polars = pl.read_csv("sales_data_large.csv")
    polars_time = time.time() - start_time
    print(f"Polars read time: {polars_time:.2f} seconds")
    #pandas
    print(f"Reading CSV with Pandas...")
    start_time = time.time()
    if mytype == "1":
        df_pandas = pd.read_csv("salary_sample_data_large.csv")
    elif mytype == "2":
        df_pandas = pd.read_csv("sales_data_large.csv")
    pandas_time = time.time() - start_time
    print(f"Pandas read time: {pandas_time:.2f} seconds")
    # DuckDb
    print(f"Reading CSV with DuckDB...")
    start_time = time.time()
    con = duckdb.connect()
    if mytype == "1":
        df_duckdb = con.execute("SELECT * FROM read_csv_auto('salary_sample_data_large.csv')").fetchdf()
    elif mytype == "2":
        df_duckdb = con.execute("SELECT * FROM read_csv_auto('sales_data_large.csv')").fetchdf()
    duckdb_time = time.time() - start_time
    print(f"DuckDB read time: {duckdb_time:.2f} seconds")
    
    return polars_time, pandas_time, duckdb_time

def read_duckdb(data_type: str):
    if data_type == "1":
        db_file = "salary_sample_data_large.duckdb"
        table = "salary_data"
    else:
        db_file = "sales_data_large.duckdb"
        table = "sales_data"

    if not os.path.exists(db_file):
        print(f"{db_file} not found. Please create the DuckDB database first (option 7).")
        return

    start_time = time.time()
    con = duckdb.connect(db_file, read_only=True)
    df = con.execute(f"SELECT * FROM {table}").fetchdf()
    con.close()
    elapsed = time.time() - start_time
    print(df.head(10).to_string(index=False))
    print(f"\nTotal rows: {len(df):,}  |  DuckDB read time: {elapsed:.2f} seconds")


def visualize_duckdb(data_type: str):
    if data_type == "1":
        db_file = "salary_sample_data_large.duckdb"
    else:
        db_file = "sales_data_large.duckdb"

    if not os.path.exists(db_file):
        print(f"{db_file} not found. Please create the DuckDB database first (option 7).")
        return None

    con = duckdb.connect(db_file, read_only=True)

    if data_type == "1":
        start_time = time.time()
        salary_by_age_group = con.execute("""
            SELECT
                CASE
                    WHEN age < 30 THEN '18-29'
                    WHEN age < 40 THEN '30-39'
                    WHEN age < 50 THEN '40-49'
                    WHEN age < 60 THEN '50-59'
                    ELSE '60+'
                END AS age_group,
                AVG(salary) AS average_salary
            FROM salary_data
            GROUP BY age_group
            ORDER BY CASE age_group
                WHEN '18-29' THEN 1
                WHEN '30-39' THEN 2
                WHEN '40-49' THEN 3
                WHEN '50-59' THEN 4
                ELSE 5
            END
        """).fetchdf()
        salary_by_age_group["average_salary"] = salary_by_age_group["average_salary"].apply(lambda x: f"{x:,.2f}")
        print("Salary by Age Group (DuckDB):")
        print(salary_by_age_group.to_string(index=False))
        viz_time1 = time.time() - start_time
        print(f"Salary by age group time: {viz_time1:.2f} seconds")

        start_time = time.time()
        country_dist = con.execute("""
            SELECT country, COUNT(*) AS count
            FROM salary_data
            GROUP BY country
            ORDER BY count DESC
        """).fetchdf()
        print("\nCountry Distribution (DuckDB):")
        print(country_dist.to_string(index=False))
        viz_time2 = time.time() - start_time
        print(f"Country distribution time: {viz_time2:.2f} seconds")

    else:
        start_time = time.time()
        sales_by_payment = con.execute("""
            SELECT payment_method, SUM(sales_amount) AS total_sales
            FROM sales_data
            GROUP BY payment_method
            ORDER BY total_sales DESC
        """).fetchdf()
        sales_by_payment["total_sales"] = sales_by_payment["total_sales"].apply(lambda x: f"{x:,.2f}")
        print("Total Sales by Payment Method (DuckDB):")
        print(sales_by_payment.to_string(index=False))
        viz_time1 = time.time() - start_time
        print(f"Sales by payment method time: {viz_time1:.2f} seconds")

        start_time = time.time()
        sales_by_region = con.execute("""
            SELECT region, SUM(sales_amount) AS total_sales
            FROM sales_data
            GROUP BY region
            ORDER BY total_sales DESC
        """).fetchdf()
        sales_by_region["total_sales"] = sales_by_region["total_sales"].apply(lambda x: f"{x:,.2f}")
        print("\nTotal Sales by Region (DuckDB):")
        print(sales_by_region.to_string(index=False))
        viz_time2 = time.time() - start_time
        print(f"Sales by region time: {viz_time2:.2f} seconds")

    con.close()
    return viz_time1, viz_time2


def compare_performance(polars_time, pandas_time, duckdb_time):
    print("\n" + "="*50)
    print("CSV Read Performance Comparison:")
    print("="*50)

    times = {"Polars": polars_time, "Pandas": pandas_time, "DuckDB": duckdb_time}
    fastest = min(times, key=times.get)

    for framework, time_taken in sorted(times.items(), key=lambda x: x[1]):
        print(f"{framework}: {time_taken:.2f} seconds")

    print(f"\n🚀 {fastest} is the fastest!")
    print("="*50)
    
def visualiize_data_Polars(data_type:str):
    if data_type == "1":
        # Salary data visualization
        start_time = time.time()
        df_polars = pl.read_csv("salary_sample_data_large.csv")
        df_polars = df_polars.with_columns(
            pl.when(pl.col("age") < 30).then(pl.lit("18-29"))
            .when(pl.col("age") < 40).then(pl.lit("30-39"))
            .when(pl.col("age") < 50).then(pl.lit("40-49"))
            .when(pl.col("age") < 60).then(pl.lit("50-59"))
            .otherwise(pl.lit("60+"))
            .alias("age_group")
        )
            
        salary_by_age_group = (
            df_polars.group_by("age_group")
            .agg(pl.col("salary").mean().alias("average_salary"))
            .sort(
                pl.when(pl.col("age_group") == "18-29").then(1)
                .when(pl.col("age_group") == "30-39").then(2)
                .when(pl.col("age_group") == "40-49").then(3)
                .when(pl.col("age_group") == "50-59").then(4)
                .otherwise(5)
            )
        )
        
        # Format with comma separators for readability
        salary_by_age_group = salary_by_age_group.with_columns(
            pl.col("average_salary").map_elements(lambda x: f"{x:,.2f}", return_dtype=pl.Utf8).alias("average_salary_formatted")
        ).drop("average_salary").rename({"average_salary_formatted": "average_salary"})
        
        print("Salary by Age Group:")
        print(salary_by_age_group)
        viz_time1 = time.time() - start_time
        print(f"Data visualization time: Polars {viz_time1:.2f} seconds")
        
        start_time = time.time()
        df_polars = pl.read_csv("salary_sample_data_large.csv")
        country_distribution = df_polars.group_by("country").agg(pl.len().alias("count")).sort("count", descending=True).head(10)
        print("\nCountry Distribution (Top 10):")
        print(country_distribution)
        viz_time2 = time.time() - start_time
        print(f"Country distribution visualization time: Polars {viz_time2:.2f} seconds")
        return viz_time1, viz_time2
    
    elif data_type == "2":
        # Sales data visualization
        start_time = time.time()
        df_polars = pl.read_csv("sales_data_large.csv")
        sales_by_payment = df_polars.group_by("payment_method").agg(pl.col("sales_amount").sum().alias("total_sales")).sort("total_sales", descending=True)
        
        sales_by_payment = sales_by_payment.with_columns(
            pl.col("total_sales").map_elements(lambda x: f"{x:,.2f}", return_dtype=pl.Utf8).alias("total_sales_formatted")
        ).drop("total_sales").rename({"total_sales_formatted": "total_sales"})
        
        print("Total Sales by Payment Method:")
        print(sales_by_payment)
        viz_time1 = time.time() - start_time
        print(f"Sales by payment method visualization time: Polars {viz_time1:.2f} seconds")
        
        start_time = time.time()
        df_polars = pl.read_csv("sales_data_large.csv")
        sales_by_region = df_polars.group_by("region").agg(pl.col("sales_amount").sum().alias("total_sales")).sort("total_sales", descending=True).head(10)
        
        sales_by_region = sales_by_region.with_columns(
            pl.col("total_sales").map_elements(lambda x: f"{x:,.2f}", return_dtype=pl.Utf8).alias("total_sales_formatted")
        ).drop("total_sales").rename({"total_sales_formatted": "total_sales"})
        
        print("\nTotal Sales by Region (Top 10):")
        print(sales_by_region)
        viz_time2 = time.time() - start_time
        print(f"Sales by region visualization time: Polars {viz_time2:.2f} seconds")
        return viz_time1, viz_time2

def visualiize_data_Pandas(data_type:str):
    if data_type == "1":
        # Salary data visualization
        start_time = time.time()
        df_pandas = pd.read_csv("salary_sample_data_large.csv")
        df_pandas["age_group"] = pd.cut(
            df_pandas["age"],
            bins=[17, 29, 39, 49, 59, float("inf")],
            labels=AGE_GROUP_ORDER,
            include_lowest=True,
        )
        salary_by_age_group = (
            df_pandas.groupby("age_group", observed=False)["salary"]
            .mean()
            .reindex(AGE_GROUP_ORDER)
            .reset_index()
        )
        salary_by_age_group["average_salary"] = salary_by_age_group["salary"].apply(lambda x: f"{x:,.2f}")
        salary_by_age_group = salary_by_age_group.drop("salary", axis=1).rename(columns={"average_salary": "average_salary"})
        print("Salary by Age Group:")
        print(salary_by_age_group)
        viz_time1 = time.time() - start_time
        print(f"Data visualization time: Pandas {viz_time1:.2f} seconds")
        
        df_pandas = pd.read_csv("salary_sample_data_large.csv")
        country_distribution = df_pandas["country"].value_counts().head(10).reset_index()
        country_distribution.columns = ["country", "count"]
        print("\nCountry Distribution (Top 10):")
        print(country_distribution)
        viz_time2 = time.time() - start_time
        return viz_time1, viz_time2
    
    elif data_type == "2":
        # Sales data visualization
        start_time = time.time()
        df_pandas = pd.read_csv("sales_data_large.csv")
        sales_by_payment = df_pandas.groupby("payment_method")["sales_amount"].sum().reset_index().sort_values("sales_amount", ascending=False)
        sales_by_payment["sales_amount"] = sales_by_payment["sales_amount"].apply(lambda x: f"{x:,.2f}")
        print("Total Sales by Payment Method:")
        print(sales_by_payment)
        viz_time1 = time.time() - start_time
        print(f"Sales by payment method visualization time: Pandas {viz_time1:.2f} seconds")
        
        df_pandas = pd.read_csv("sales_data_large.csv")
        sales_by_region = df_pandas.groupby("region")["sales_amount"].sum().reset_index().sort_values("sales_amount", ascending=False).head(10)
        sales_by_region["sales_amount"] = sales_by_region["sales_amount"].apply(lambda x: f"{x:,.2f}")
        print("\nTotal Sales by Region (Top 10):")
        print(sales_by_region)
        viz_time2 = time.time() - start_time
        print(f"Sales by region visualization time: Pandas {viz_time2:.2f} seconds")
        return viz_time1, viz_time2

def visualize_data_DuckDb(data_type:str):
    # Use DuckDB to read the CSV and perform the same analysis
    import duckdb
    
    if data_type == "1":
        # Salary data visualization
        start_time = time.time()
        con = duckdb.connect()
        salary_by_age_group = con.execute("""
            SELECT 
                CASE 
                    WHEN age < 30 THEN '18-29'
                    WHEN age < 40 THEN '30-39'
                    WHEN age < 50 THEN '40-49'
                    WHEN age < 60 THEN '50-59'
                    ELSE '60+'
                END AS age_group,
                AVG(salary) AS average_salary
            FROM read_csv_auto('salary_sample_data_large.csv')
            GROUP BY age_group
            ORDER BY CASE age_group
                WHEN '18-29' THEN 1
                WHEN '30-39' THEN 2
                WHEN '40-49' THEN 3
                WHEN '50-59' THEN 4
                ELSE 5
            END
        """).fetchdf()
        
        salary_by_age_group["average_salary"] = salary_by_age_group["average_salary"].apply(lambda x: f"{x:,.2f}")
        print("Salary by Age Group:")
        print(salary_by_age_group.to_string(index=False))
        viz_time1 = time.time() - start_time
        print(f"Data visualization time: DuckDB {viz_time1:.2f} seconds")
        
        start_time = time.time()
        con = duckdb.connect()
        country_distribution = con.execute("""
            SELECT country, COUNT(*) AS count
            FROM read_csv_auto('salary_sample_data_large.csv')
            GROUP BY country
            ORDER BY count DESC
            LIMIT 10
        """).fetchdf()
        
        print("\nCountry Distribution (Top 10):")
        print(country_distribution.to_string(index=False))
        viz_time2 = time.time() - start_time
        print(f"Country distribution visualization time: DuckDB {viz_time2:.2f} seconds")
        return viz_time1, viz_time2
    
    elif data_type == "2":
        # Sales data visualization
        start_time = time.time()
        con = duckdb.connect()
        sales_by_payment = con.execute("""
            SELECT payment_method, SUM(sales_amount) AS total_sales
            FROM read_csv_auto('sales_data_large.csv')
            GROUP BY payment_method
            ORDER BY total_sales DESC
        """).fetchdf()
        
        sales_by_payment["total_sales"] = sales_by_payment["total_sales"].apply(lambda x: f"{x:,.2f}")
        print("Total Sales by Payment Method:")
        print(sales_by_payment.to_string(index=False))
        viz_time1 = time.time() - start_time
        print(f"Sales by payment method visualization time: DuckDB {viz_time1:.2f} seconds")
        
        start_time = time.time()
        con = duckdb.connect()
        sales_by_region = con.execute("""
            SELECT region, SUM(sales_amount) AS total_sales
            FROM read_csv_auto('sales_data_large.csv')
            GROUP BY region
            ORDER BY total_sales DESC
            LIMIT 10
        """).fetchdf()
        
        sales_by_region["total_sales"] = sales_by_region["total_sales"].apply(lambda x: f"{x:,.2f}")
        print("\nTotal Sales by Region (Top 10):")
        print(sales_by_region.to_string(index=False))
        viz_time2 = time.time() - start_time
        print(f"Sales by region visualization time: DuckDB {viz_time2:.2f} seconds")
        return viz_time1, viz_time2

def compare_visualization_performance(polars_time, pandas_time, duckdb_time):
    print("\n" + "="*50)
    print("Visualization Performance Comparison:")
    print("="*50)
    
    times = {"Polars": polars_time, "Pandas": pandas_time, "DuckDB": duckdb_time}
    fastest = min(times, key=times.get)
    
    for framework, time_taken in sorted(times.items(), key=lambda x: x[1]):
        print(f"{framework}: {time_taken:.2f} seconds")
    
    print(f"\n🚀 {fastest} is the fastest!")
    print("="*50)

def visualize_country_distribution(data_type:str):
    import matplotlib.pyplot as plt
    if data_type == "1":
        df_pandas = pd.read_csv("salary_sample_data_large.csv")
    elif data_type == "2":
        df_pandas = pd.read_csv("sales_data_large.csv")
    country_counts = df_pandas['country'].value_counts().head(10)
    
    plt.figure(figsize=(10, 6))
    country_counts.plot(kind='bar')
    plt.title('Top 10 Countries in the Dataset')
    plt.xlabel('Country')
    plt.ylabel('Count')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
 
 
 
def delete_csv_files():
    final = input("Are you sure you want to delete the CSV files? This action cannot be undone. (yes/no): ")
    if final.lower() == "yes":
        script_dir = os.path.dirname(os.path.abspath(__file__))
        files_to_delete = ["salary_sample_data_large.csv", "sales_data_large.csv"]
        for file in files_to_delete:
            full_path = os.path.join(script_dir, file)
            if os.path.exists(full_path):
                os.remove(full_path)
                print(f"Deleted {file}")
            else:
                print(f"{file} does not exist. Skipping deletion.")

def delete_duckdb_databases():
    final = input("Are you sure you want to delete the DuckDB database files? This action cannot be undone. (yes/no): ")
    if final.lower() == "yes":  
        script_dir = os.path.dirname(os.path.abspath(__file__))
        files_to_delete = ["salary_sample_data_large.duckdb", "sales_data_large.duckdb"]
        for file in files_to_delete:
            full_path = os.path.join(script_dir, file)
            if os.path.exists(full_path):
                os.remove(full_path)
                print(f"Deleted {file}")
            else:
                print(f"{file} does not exist. Skipping deletion.")
            
            
            
            
            
            
            
            
            
            
        
if __name__ == "__main__":
    mainmenu()