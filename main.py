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


def _generate_salary_chunk(task):
    n, config = task
    fake = Faker()
    components = config.get("components", DEFAULT_SALARY_COMPONENTS)
    return [
        _build_row(fake, components, SALARY_COMPONENT_GENERATORS, config)
        for _ in tqdm(range(n), desc="Generating salary data")
    ]


def _generate_sales_chunk(task):
    n, config = task
    fake = Faker()
    components = config.get("components", DEFAULT_SALES_COMPONENTS)
    return [
        _build_row(fake, components, SALES_COMPONENT_GENERATORS, config)
        for _ in tqdm(range(n), desc="Generating sales data")
    ]

AGE_GROUP_ORDER = ["18-29", "30-39", "40-49", "50-59", "60+"]

DEFAULT_SALARY_COMPONENTS = ["id", "name", "age", "email", "salary", "gender", "country"]
DEFAULT_SALES_COMPONENTS = [
    "sale_id",
    "product",
    "quantity",
    "price",
    "sale_date",
    "customer_id",
    "payment_method",
    "city",
    "country",
    "region",
    "sales_amount",
]


def _gen_uuid(fake, config):
    return fake.uuid4()


def _gen_name(fake, config):
    return fake.name()


def _gen_age(fake, config):
    return random.randint(config["age_min"], config["age_max"])


def _gen_email(fake, config):
    return fake.email()


def _gen_salary(fake, config):
    return round(random.uniform(config["salary_min"], config["salary_max"]), 2)


def _gen_gender(fake, config):
    return fake.random_element(elements=tuple(config["genders"]))


def _gen_country(fake, config):
    countries = config.get("countries", [])
    if countries:
        return fake.random_element(elements=tuple(countries))
    return fake.country()


def _gen_product(fake, config):
    return fake.word()


def _gen_quantity(fake, config):
    return random.randint(config["quantity_min"], config["quantity_max"])


def _gen_price(fake, config):
    return round(random.uniform(config["price_min"], config["price_max"]), 2)


def _gen_sale_date(fake, config):
    return str(fake.date_this_decade())


def _gen_payment_method(fake, config):
    return fake.random_element(elements=tuple(config["payment_methods"]))


def _gen_city(fake, config):
    return fake.city()


def _gen_region(fake, config):
    return fake.state()


def _gen_sales_amount(fake, config):
    return round(random.uniform(config["sales_amount_min"], config["sales_amount_max"]), 2)


SALARY_COMPONENT_GENERATORS = {
    "id": _gen_uuid,
    "name": _gen_name,
    "age": _gen_age,
    "email": _gen_email,
    "salary": _gen_salary,
    "gender": _gen_gender,
    "country": _gen_country,
}

SALES_COMPONENT_GENERATORS = {
    "sale_id": _gen_uuid,
    "product": _gen_product,
    "quantity": _gen_quantity,
    "price": _gen_price,
    "sale_date": _gen_sale_date,
    "customer_id": _gen_uuid,
    "payment_method": _gen_payment_method,
    "city": _gen_city,
    "country": _gen_country,
    "region": _gen_region,
    "sales_amount": _gen_sales_amount,
}


def _build_row(fake, components, generator_map, config):
    row = {}
    for component in components:
        generator = generator_map.get(component)
        if generator:
            row[component] = generator(fake, config)
    return row


def _split_csv_values(raw_value):
    return [value.strip() for value in raw_value.split(",") if value.strip()]


def _input_int(prompt, default_value, min_value=None, max_value=None):
    while True:
        raw = input(f"{prompt} [{default_value}]: ").strip()
        if raw == "":
            return default_value
        try:
            value = int(raw)
        except ValueError:
            print("Please enter a valid whole number.")
            continue
        if min_value is not None and value < min_value:
            print(f"Value must be >= {min_value}.")
            continue
        if max_value is not None and value > max_value:
            print(f"Value must be <= {max_value}.")
            continue
        return value


def _input_float(prompt, default_value, min_value=None, max_value=None):
    while True:
        raw = input(f"{prompt} [{default_value}]: ").strip()
        if raw == "":
            return default_value
        try:
            value = float(raw)
        except ValueError:
            print("Please enter a valid number.")
            continue
        if min_value is not None and value < min_value:
            print(f"Value must be >= {min_value}.")
            continue
        if max_value is not None and value > max_value:
            print(f"Value must be <= {max_value}.")
            continue
        return value


def _input_components(available_components, default_components):
    print("Select components to include (comma-separated numbers, press Enter for all defaults):")
    for idx, name in enumerate(available_components, start=1):
        print(f"{idx}. {name}")

    raw = input("Components: ").strip()
    if raw == "":
        return default_components

    selected = []
    for item in _split_csv_values(raw):
        if not item.isdigit():
            continue
        index = int(item)
        if 1 <= index <= len(available_components):
            selected.append(available_components[index - 1])

    if not selected:
        print("No valid components selected. Using defaults.")
        return default_components

    return selected


def _input_single_field(prompt, fields):
    print(prompt)
    for idx, field in enumerate(fields, start=1):
        print(f"{idx}. {field}")
    while True:
        raw = input("Select field number: ").strip()
        if not raw.isdigit():
            print("Please enter a valid field number.")
            continue
        index = int(raw)
        if 1 <= index <= len(fields):
            return fields[index - 1]
        print("Field number out of range.")


def _input_aggregation_method():
    print("Aggregation method:")
    print("1. count")
    print("2. sum")
    print("3. mean")
    mapping = {"1": "count", "2": "sum", "3": "mean"}
    while True:
        raw = input("Select aggregation method [1]: ").strip() or "1"
        method = mapping.get(raw)
        if method:
            return method
        print("Invalid selection. Choose 1, 2, or 3.")


def _quote_identifier(identifier):
    return '"' + identifier.replace('"', '""') + '"'


def _build_custom_visualization_params(data_type):
    default_csv = "salary_sample_data_custom.csv" if data_type == "1" else "sales_data_custom.csv"
    csv_file = input(f"Custom CSV file [{default_csv}]: ").strip() or default_csv
    if not os.path.exists(csv_file):
        print(f"{csv_file} not found.")
        return None
    return {"csv_file": csv_file}


def _visualize_custom_polars(params):
    csv_file = params["csv_file"]

    start_time = time.time()
    df = pl.read_csv(csv_file)

    # Separate numeric and string columns
    numeric_cols = [c for c in df.columns if df[c].dtype in (pl.Int8, pl.Int16, pl.Int32, pl.Int64,
                                                               pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
                                                               pl.Float32, pl.Float64)]
    cat_cols = [c for c in df.columns if df[c].dtype == pl.Utf8 or df[c].dtype == pl.String]

    print("\n--- Polars: Numeric Summary ---")
    if numeric_cols:
        print(df.select(numeric_cols).describe())

    print("\n--- Polars: Categorical Distributions ---")
    for col in cat_cols:
        dist = (
            df.group_by(col)
            .agg(pl.len().alias("count"))
            .sort("count", descending=True)
        )
        print(f"\n{col}:")
        print(dist)

    elapsed = time.time() - start_time
    print(f"\nPolars total profile time: {elapsed:.2f} seconds")
    return elapsed, 0.0


def _visualize_custom_pandas(params):
    csv_file = params["csv_file"]

    start_time = time.time()
    df = pd.read_csv(csv_file)

    numeric_df = df.select_dtypes(include="number")
    cat_cols = df.select_dtypes(include="object").columns.tolist()

    print("\n--- Pandas: Numeric Summary ---")
    if not numeric_df.empty:
        print(numeric_df.describe())

    print("\n--- Pandas: Categorical Distributions ---")
    for col in cat_cols:
        dist = df[col].value_counts().reset_index()
        dist.columns = [col, "count"]
        print(f"\n{col}:")
        print(dist)

    elapsed = time.time() - start_time
    print(f"\nPandas total profile time: {elapsed:.2f} seconds")
    return elapsed, 0.0


def _visualize_custom_duckdb(params):
    csv_file = params["csv_file"]
    csv_escaped = csv_file.replace("'", "''")

    con = duckdb.connect()
    start_time = time.time()

    # Use DuckDB DESCRIBE to get column info
    schema_df = con.execute(f"DESCRIBE SELECT * FROM read_csv_auto('{csv_escaped}')").fetchdf()
    numeric_types = {"INTEGER", "BIGINT", "DOUBLE", "FLOAT", "HUGEINT", "SMALLINT", "TINYINT",
                     "DECIMAL", "REAL", "UBIGINT", "UINTEGER", "USMALLINT", "UTINYINT"}
    numeric_cols = [row["column_name"] for _, row in schema_df.iterrows()
                    if any(t in str(row["column_type"]).upper() for t in numeric_types)]
    cat_cols = [row["column_name"] for _, row in schema_df.iterrows()
                if str(row["column_type"]).upper() in ("VARCHAR", "TEXT", "STRING")]

    print("\n--- DuckDB: Numeric Summary ---")
    if numeric_cols:
        num_exprs = ", ".join(
            f"MIN({_quote_identifier(c)}) AS {_quote_identifier('min_' + c)}, "
            f"MAX({_quote_identifier(c)}) AS {_quote_identifier('max_' + c)}, "
            f"AVG({_quote_identifier(c)}) AS {_quote_identifier('avg_' + c)}, "
            f"SUM({_quote_identifier(c)}) AS {_quote_identifier('sum_' + c)}"
            for c in numeric_cols
        )
        summary_df = con.execute(
            f"SELECT {num_exprs} FROM read_csv_auto('{csv_escaped}')"
        ).fetchdf()
        # Transpose for readability
        print(summary_df.T.rename(columns={0: "value"}).to_string())

    print("\n--- DuckDB: Categorical Distributions ---")
    for col in cat_cols:
        ident = _quote_identifier(col)
        dist_df = con.execute(
            f"""
            SELECT {ident} AS value, COUNT(*) AS count
            FROM read_csv_auto('{csv_escaped}')
            GROUP BY {ident}
            ORDER BY count DESC
            """
        ).fetchdf()
        print(f"\n{col}:")
        print(dist_df.to_string(index=False))

    elapsed = time.time() - start_time
    con.close()
    print(f"\nDuckDB total profile time: {elapsed:.2f} seconds")
    return elapsed, 0.0


def run_custom_visualization_benchmark():
    data_type = input("Select custom dataset type (1=Salary, 2=Sales): ").strip()
    if data_type not in {"1", "2"}:
        print("Invalid selection. Please choose 1 or 2.")
        return

    params = _build_custom_visualization_params(data_type)
    if not params:
        return

    csv_file = params["csv_file"]
    label = "Salary" if data_type == "1" else "Sales"
    print(f"\nVisualizing {label} data from: {csv_file}")
    print("=" * 50)

    try:
        polars_times = visualiize_data_Polars(data_type, params)
        pandas_times = visualiize_data_Pandas(data_type, params)
        duckdb_times = visualize_data_DuckDb(data_type, params)
    except Exception as err:
        print(f"Custom visualization failed: {err}")
        return

    if polars_times and pandas_times and duckdb_times:
        compare_visualization_performance(
            polars_times[0] + polars_times[1],
            pandas_times[0] + pandas_times[1],
            duckdb_times[0] + duckdb_times[1],
        )


def _default_salary_config(total_rows=1_000_000):
    return {
        "rows": total_rows,
        "components": DEFAULT_SALARY_COMPONENTS,
        "age_min": 18,
        "age_max": 80,
        "salary_min": 30000.0,
        "salary_max": 150000.0,
        "genders": ["Male", "Female"],
        "countries": [],
    }


def _default_sales_config(total_rows=1_000_000):
    return {
        "rows": total_rows,
        "components": DEFAULT_SALES_COMPONENTS,
        "quantity_min": 1,
        "quantity_max": 20,
        "price_min": 10.0,
        "price_max": 500.0,
        "payment_methods": ["Credit Card", "PayPal", "Bank Transfer", "Cash"],
        "sales_amount_min": 10.0,
        "sales_amount_max": 10000.0,
        "countries": [],
    }


def _build_custom_config(data_type):
    if data_type == "1":
        config = _default_salary_config(_input_int("Number of rows", 1_000_000, 1))
        config["components"] = _input_components(DEFAULT_SALARY_COMPONENTS, DEFAULT_SALARY_COMPONENTS)

        if "age" in config["components"]:
            config["age_min"] = _input_int("Minimum age", 18, 0)
            config["age_max"] = _input_int("Maximum age", 80, config["age_min"])
        if "salary" in config["components"]:
            config["salary_min"] = _input_float("Minimum salary", 30000.0, 0)
            config["salary_max"] = _input_float("Maximum salary", 150000.0, config["salary_min"])
        if "gender" in config["components"]:
            raw_genders = input("Gender values (comma-separated) [Male,Female]: ").strip()
            if raw_genders:
                parsed = _split_csv_values(raw_genders)
                if parsed:
                    config["genders"] = parsed
        if "country" in config["components"]:
            raw_countries = input("Country values (comma-separated, Enter for random countries): ").strip()
            if raw_countries:
                config["countries"] = _split_csv_values(raw_countries)

        default_name = "salary_sample_data_custom.csv"
    else:
        config = _default_sales_config(_input_int("Number of rows", 1_000_000, 1))
        config["components"] = _input_components(DEFAULT_SALES_COMPONENTS, DEFAULT_SALES_COMPONENTS)

        if "quantity" in config["components"]:
            config["quantity_min"] = _input_int("Minimum quantity", 1, 1)
            config["quantity_max"] = _input_int("Maximum quantity", 20, config["quantity_min"])
        if "price" in config["components"]:
            config["price_min"] = _input_float("Minimum price", 10.0, 0)
            config["price_max"] = _input_float("Maximum price", 500.0, config["price_min"])
        if "sales_amount" in config["components"]:
            config["sales_amount_min"] = _input_float("Minimum sales amount", 10.0, 0)
            config["sales_amount_max"] = _input_float("Maximum sales amount", 10000.0, config["sales_amount_min"])
        if "payment_method" in config["components"]:
            raw_methods = input("Payment methods (comma-separated) [Credit Card,PayPal,Bank Transfer,Cash]: ").strip()
            if raw_methods:
                parsed = _split_csv_values(raw_methods)
                if parsed:
                    config["payment_methods"] = parsed
        if "country" in config["components"]:
            raw_countries = input("Country values (comma-separated, Enter for random countries): ").strip()
            if raw_countries:
                config["countries"] = _split_csv_values(raw_countries)

        default_name = "sales_data_custom.csv"

    output_file = input(f"Output CSV filename [{default_name}]: ").strip()
    config["output_file"] = output_file if output_file else default_name
    return config


def _build_visualization_params(data_type):
    if data_type == "1":
        default_csv = "salary_sample_data_large.csv"
        default_db = "salary_sample_data_large.duckdb"
    else:
        default_csv = "sales_data_large.csv"
        default_db = "sales_data_large.duckdb"

    csv_file = input(f"CSV file for visualization [{default_csv}]: ").strip()
    db_file = input(f"DuckDB file for visualization [{default_db}]: ").strip()
    top_n = _input_int("Top N rows for distribution outputs", 10, 1)

    return {
        "csv_file": csv_file if csv_file else default_csv,
        "db_file": db_file if db_file else default_db,
        "top_n": top_n,
    }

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
11. Custom Data Generation (Component-based)
12. Visualize Custom CSV (Field-based)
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
            params = _build_visualization_params("1")
            polars_times = visualiize_data_Polars("1", params)
            pandas_times = visualiize_data_Pandas("1", params)
            duckdb_times = visualize_data_DuckDb("1", params)
            if not polars_times or not pandas_times or not duckdb_times:
                print("Visualization comparison canceled due to missing data/columns.")
                continue
            polars_viz_time1, polars_viz_time2 = polars_times
            pandas_viz_time1, pandas_viz_time2 = pandas_times
            duckdb_viz_time1, duckdb_viz_time2 = duckdb_times
            compare_visualization_performance(polars_viz_time1 + polars_viz_time2, pandas_viz_time1 + pandas_viz_time2, duckdb_viz_time1 + duckdb_viz_time2)
        elif data_type == "6":
            print("Visualizing sales data...")
            params = _build_visualization_params("2")
            polars_times = visualiize_data_Polars("2", params)
            pandas_times = visualiize_data_Pandas("2", params)
            duckdb_times = visualize_data_DuckDb("2", params)
            if not polars_times or not pandas_times or not duckdb_times:
                print("Visualization comparison canceled due to missing data/columns.")
                continue
            polars_viz_time1, polars_viz_time2 = polars_times
            pandas_viz_time1, pandas_viz_time2 = pandas_times
            duckdb_viz_time1, duckdb_viz_time2 = duckdb_times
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
        elif data_type == "11":
            print("Custom data generation...")
            generate_custom_data()
        elif data_type == "12":
            print("Visualizing custom CSV with selected fields...")
            run_custom_visualization_benchmark()
        elif data_type == "14":
            print("Exiting the program. Goodbye!")
            print("😊   👋")
            break


def generate_custom_data():
    data_type = input("Select dataset type (1=Salary, 2=Sales): ").strip()
    if data_type not in {"1", "2"}:
        print("Invalid selection. Please choose 1 or 2.")
        return

    config = _build_custom_config(data_type)
    output_file = config["output_file"]

    if os.path.exists(output_file):
        overwrite = input(f"{output_file} already exists. Overwrite? (yes/no): ").strip().lower()
        if overwrite != "yes":
            print("Custom data generation canceled.")
            return

    workers = multiprocessing.cpu_count()
    total_rows = config["rows"]
    chunk = total_rows // workers
    sizes = [chunk] * workers
    sizes[-1] += total_rows - sum(sizes)
    tasks = [(size, config) for size in sizes if size > 0]

    print(f"Using {workers} processes...")
    if data_type == "1":
        with ProcessPoolExecutor(max_workers=workers) as executor:
            chunks = list(tqdm(executor.map(_generate_salary_chunk, tasks), total=len(tasks), desc="Generating data"))
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            chunks = list(tqdm(executor.map(_generate_sales_chunk, tasks), total=len(tasks), desc="Generating data"))

    rows = [row for part in chunks for row in part]
    pl.from_dicts(rows).write_csv(output_file)
    print(f"Generated {output_file} with {len(rows):,} rows.")

def run_duckdb_source_comparison():
    dataset_type = input("Select dataset for DuckDB visualization comparison (1=Salary, 2=Sales): ").strip()
    if dataset_type not in {"1", "2"}:
        print("Invalid selection. Please choose 1 or 2.")
        return

    params = _build_visualization_params(dataset_type)

    print("a. Visualize using read_csv_auto(...)")
    csv_times = visualize_data_DuckDb(dataset_type, params)
    if not csv_times:
        return
    csv_viz_time1, csv_viz_time2 = csv_times
    csv_total = csv_viz_time1 + csv_viz_time2

    print("\nb. Visualize using DuckDB database file")
    db_times = visualize_duckdb(dataset_type, params)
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
        config = _default_salary_config(total_rows=1_000_000)
        tasks = [(size, config) for size in sizes if size > 0]

        print(f"Using {workers} processes...")
        with ProcessPoolExecutor(max_workers=workers) as executor:
            chunks = list(tqdm(executor.map(_generate_salary_chunk, tasks), total=len(tasks), desc="Generating data"))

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
    config = _default_sales_config(total_rows=1_000_000)
    tasks = [(size, config) for size in sizes if size > 0]

    print(f"Using {workers} processes...")
    with ProcessPoolExecutor(max_workers=workers) as executor:
        chunks = list(tqdm(executor.map(_generate_sales_chunk, tasks), total=len(tasks), desc="Generating data"))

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


def visualize_duckdb(data_type: str, params=None):
    params = params or {}
    if data_type == "1":
        default_db = "salary_sample_data_large.duckdb"
        table = "salary_data"
    else:
        default_db = "sales_data_large.duckdb"
        table = "sales_data"
    db_file = params.get("db_file", default_db)
    top_n = params.get("top_n", 10)

    if not os.path.exists(db_file):
        print(f"{db_file} not found. Please create the DuckDB database first (option 7).")
        return None

    con = duckdb.connect(db_file, read_only=True)
    columns = [row[1] for row in con.execute(f"PRAGMA table_info('{table}')").fetchall()]

    if data_type == "1":
        required = {"age", "salary", "country"}
        if not required.issubset(set(columns)):
            print(f"Skipping DuckDB DB visualization. Missing columns: {sorted(required - set(columns))}")
            con.close()
            return None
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
        country_dist = con.execute(f"""
            SELECT country, COUNT(*) AS count
            FROM salary_data
            GROUP BY country
            ORDER BY count DESC
            LIMIT {int(top_n)}
        """).fetchdf()
        print("\nCountry Distribution (DuckDB):")
        print(country_dist.to_string(index=False))
        viz_time2 = time.time() - start_time
        print(f"Country distribution time: {viz_time2:.2f} seconds")

    else:
        required = {"payment_method", "sales_amount", "region"}
        if not required.issubset(set(columns)):
            print(f"Skipping DuckDB DB visualization. Missing columns: {sorted(required - set(columns))}")
            con.close()
            return None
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
        sales_by_region = con.execute(f"""
            SELECT region, SUM(sales_amount) AS total_sales
            FROM sales_data
            GROUP BY region
            ORDER BY total_sales DESC
            LIMIT {int(top_n)}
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
    
def visualiize_data_Polars(data_type:str, params=None):
    params = params or {}
    csv_file = params.get("csv_file", "salary_sample_data_large.csv" if data_type == "1" else "sales_data_large.csv")
    top_n = params.get("top_n", 10)

    if not os.path.exists(csv_file):
        print(f"{csv_file} not found.")
        return None

    if data_type == "1":
        # Salary data visualization
        start_time = time.time()
        df_polars = pl.read_csv(csv_file)
        required = {"age", "salary", "country"}
        if not required.issubset(set(df_polars.columns)):
            print(f"Skipping Polars visualization. Missing columns: {sorted(required - set(df_polars.columns))}")
            return None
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
        df_polars = pl.read_csv(csv_file)
        country_distribution = df_polars.group_by("country").agg(pl.len().alias("count")).sort("count", descending=True).head(top_n)
        print("\nCountry Distribution (Top 10):")
        print(country_distribution)
        viz_time2 = time.time() - start_time
        print(f"Country distribution visualization time: Polars {viz_time2:.2f} seconds")
        return viz_time1, viz_time2
    
    elif data_type == "2":
        # Sales data visualization
        start_time = time.time()
        df_polars = pl.read_csv(csv_file)
        required = {"payment_method", "sales_amount", "region"}
        if not required.issubset(set(df_polars.columns)):
            print(f"Skipping Polars visualization. Missing columns: {sorted(required - set(df_polars.columns))}")
            return None
        sales_by_payment = df_polars.group_by("payment_method").agg(pl.col("sales_amount").sum().alias("total_sales")).sort("total_sales", descending=True)
        
        sales_by_payment = sales_by_payment.with_columns(
            pl.col("total_sales").map_elements(lambda x: f"{x:,.2f}", return_dtype=pl.Utf8).alias("total_sales_formatted")
        ).drop("total_sales").rename({"total_sales_formatted": "total_sales"})
        
        print("Total Sales by Payment Method:")
        print(sales_by_payment)
        viz_time1 = time.time() - start_time
        print(f"Sales by payment method visualization time: Polars {viz_time1:.2f} seconds")
        
        start_time = time.time()
        df_polars = pl.read_csv(csv_file)
        sales_by_region = df_polars.group_by("region").agg(pl.col("sales_amount").sum().alias("total_sales")).sort("total_sales", descending=True).head(top_n)
        
        sales_by_region = sales_by_region.with_columns(
            pl.col("total_sales").map_elements(lambda x: f"{x:,.2f}", return_dtype=pl.Utf8).alias("total_sales_formatted")
        ).drop("total_sales").rename({"total_sales_formatted": "total_sales"})
        
        print("\nTotal Sales by Region (Top 10):")
        print(sales_by_region)
        viz_time2 = time.time() - start_time
        print(f"Sales by region visualization time: Polars {viz_time2:.2f} seconds")
        return viz_time1, viz_time2

def visualiize_data_Pandas(data_type:str, params=None):
    params = params or {}
    csv_file = params.get("csv_file", "salary_sample_data_large.csv" if data_type == "1" else "sales_data_large.csv")
    top_n = params.get("top_n", 10)

    if not os.path.exists(csv_file):
        print(f"{csv_file} not found.")
        return None

    if data_type == "1":
        # Salary data visualization
        start_time = time.time()
        df_pandas = pd.read_csv(csv_file)
        required = {"age", "salary", "country"}
        if not required.issubset(set(df_pandas.columns)):
            print(f"Skipping Pandas visualization. Missing columns: {sorted(required - set(df_pandas.columns))}")
            return None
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
        
        df_pandas = pd.read_csv(csv_file)
        country_distribution = df_pandas["country"].value_counts().head(top_n).reset_index()
        country_distribution.columns = ["country", "count"]
        print("\nCountry Distribution (Top 10):")
        print(country_distribution)
        viz_time2 = time.time() - start_time
        return viz_time1, viz_time2
    
    elif data_type == "2":
        # Sales data visualization
        start_time = time.time()
        df_pandas = pd.read_csv(csv_file)
        required = {"payment_method", "sales_amount", "region"}
        if not required.issubset(set(df_pandas.columns)):
            print(f"Skipping Pandas visualization. Missing columns: {sorted(required - set(df_pandas.columns))}")
            return None
        sales_by_payment = df_pandas.groupby("payment_method")["sales_amount"].sum().reset_index().sort_values("sales_amount", ascending=False)
        sales_by_payment["sales_amount"] = sales_by_payment["sales_amount"].apply(lambda x: f"{x:,.2f}")
        print("Total Sales by Payment Method:")
        print(sales_by_payment)
        viz_time1 = time.time() - start_time
        print(f"Sales by payment method visualization time: Pandas {viz_time1:.2f} seconds")
        
        df_pandas = pd.read_csv(csv_file)
        sales_by_region = df_pandas.groupby("region")["sales_amount"].sum().reset_index().sort_values("sales_amount", ascending=False).head(top_n)
        sales_by_region["sales_amount"] = sales_by_region["sales_amount"].apply(lambda x: f"{x:,.2f}")
        print("\nTotal Sales by Region (Top 10):")
        print(sales_by_region)
        viz_time2 = time.time() - start_time
        print(f"Sales by region visualization time: Pandas {viz_time2:.2f} seconds")
        return viz_time1, viz_time2

def visualize_data_DuckDb(data_type:str, params=None):
    # Use DuckDB to read the CSV and perform the same analysis
    params = params or {}
    csv_file = params.get("csv_file", "salary_sample_data_large.csv" if data_type == "1" else "sales_data_large.csv")
    top_n = params.get("top_n", 10)

    if not os.path.exists(csv_file):
        print(f"{csv_file} not found.")
        return None

    csv_escaped = csv_file.replace("'", "''")

    con = duckdb.connect()
    
    if data_type == "1":
        cols = [row[0] for row in con.execute(f"SELECT * FROM read_csv_auto('{csv_escaped}') LIMIT 0").description]
        required = {"age", "salary", "country"}
        if not required.issubset(set(cols)):
            print(f"Skipping DuckDB CSV visualization. Missing columns: {sorted(required - set(cols))}")
            con.close()
            return None
        # Salary data visualization
        start_time = time.time()
        salary_by_age_group = con.execute(f"""
            SELECT 
                CASE 
                    WHEN age < 30 THEN '18-29'
                    WHEN age < 40 THEN '30-39'
                    WHEN age < 50 THEN '40-49'
                    WHEN age < 60 THEN '50-59'
                    ELSE '60+'
                END AS age_group,
                AVG(salary) AS average_salary
            FROM read_csv_auto('{csv_escaped}')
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
        country_distribution = con.execute(f"""
            SELECT country, COUNT(*) AS count
            FROM read_csv_auto('{csv_escaped}')
            GROUP BY country
            ORDER BY count DESC
            LIMIT {int(top_n)}
        """).fetchdf()
        
        print("\nCountry Distribution (Top 10):")
        print(country_distribution.to_string(index=False))
        viz_time2 = time.time() - start_time
        print(f"Country distribution visualization time: DuckDB {viz_time2:.2f} seconds")
        con.close()
        return viz_time1, viz_time2
    
    elif data_type == "2":
        cols = [row[0] for row in con.execute(f"SELECT * FROM read_csv_auto('{csv_escaped}') LIMIT 0").description]
        required = {"payment_method", "sales_amount", "region"}
        if not required.issubset(set(cols)):
            print(f"Skipping DuckDB CSV visualization. Missing columns: {sorted(required - set(cols))}")
            con.close()
            return None
        # Sales data visualization
        start_time = time.time()
        sales_by_payment = con.execute(f"""
            SELECT payment_method, SUM(sales_amount) AS total_sales
            FROM read_csv_auto('{csv_escaped}')
            GROUP BY payment_method
            ORDER BY total_sales DESC
        """).fetchdf()
        
        sales_by_payment["total_sales"] = sales_by_payment["total_sales"].apply(lambda x: f"{x:,.2f}")
        print("Total Sales by Payment Method:")
        print(sales_by_payment.to_string(index=False))
        viz_time1 = time.time() - start_time
        print(f"Sales by payment method visualization time: DuckDB {viz_time1:.2f} seconds")
        
        start_time = time.time()
        sales_by_region = con.execute(f"""
            SELECT region, SUM(sales_amount) AS total_sales
            FROM read_csv_auto('{csv_escaped}')
            GROUP BY region
            ORDER BY total_sales DESC
            LIMIT {int(top_n)}
        """).fetchdf()
        
        sales_by_region["total_sales"] = sales_by_region["total_sales"].apply(lambda x: f"{x:,.2f}")
        print("\nTotal Sales by Region (Top 10):")
        print(sales_by_region.to_string(index=False))
        viz_time2 = time.time() - start_time
        print(f"Sales by region visualization time: DuckDB {viz_time2:.2f} seconds")
        con.close()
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
        files_to_delete = ["salary_sample_data_large.csv", "sales_data_large.csv", "salary_sample_data_custom.csv", "sales_data_custom.csv"]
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
        files_to_delete = ["salary_sample_data_large.duckdb", "sales_data_large.duckdb", "salary_sample_data_custom.duckdb", "sales_data_custom.duckdb"]
        for file in files_to_delete:
            full_path = os.path.join(script_dir, file)
            if os.path.exists(full_path):
                os.remove(full_path)
                print(f"Deleted {file}")
            else:
                print(f"{file} does not exist. Skipping deletion.")
            
            
            
            
            
            
            
            
            
            
        
if __name__ == "__main__":
    mainmenu()