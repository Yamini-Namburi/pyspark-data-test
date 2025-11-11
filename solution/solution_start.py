# Import required libraries
import argparse  # Used for parsing command-line arguments
import os    # Provides OS-level file and directory operations
from pyspark.sql import SparkSession, DataFrame, functions as F

# Function to read input data into DataFrames
def read_input_data(
    spark: SparkSession,
    customers_location: str,
    products_location: str,
    transactions_location: str,
) -> tuple[DataFrame, DataFrame, DataFrame]:
    
    """
    Reads input data from CSV and JSON files into PySpark DataFrames.
    Returns three DataFrames: customers, products, and transactions.
    """
    # Read customers data (CSV with header row)
    customers_df = spark.read.csv(customers_location, header=True)
    # Read products data (CSV with header row)
    products_df = spark.read.csv(products_location, header=True)
    # Read transactions data (JSON format, multiLine=True to handle multi-line JSON arrays)
    transactions_df = spark.read.json(transactions_location, multiLine=True)

    # Return all three DataFrames as a tuple
    return customers_df, products_df, transactions_df

# Function to perform transformations & analysis
 
def run_transformations(
    spark: SparkSession,
    customers_location: str,
    products_location: str,
    transactions_location: str,
    output_location: str
):
    """
    Runs all data transformations and analyses:
      - Flattens nested JSON baskets
      - Joins customers, products, and transactions
      - Performs aggregations (top spenders, categories, etc.)
      - Saves results as CSV files
    """
    # Load all input datasets

    customers_df, products_df, transactions_df = read_input_data(
        spark,
        customers_location,
        products_location,
        transactions_location
    )

    # Flatten basket items

    # Each transaction has a 'basket' (array of products) → explode() creates one row per product

    exploded_df = transactions_df.withColumn("basket", F.explode("basket"))

    # Select and rename relevant columns after flattening

    exploded_df = exploded_df.select(
        "customer_id",          # customer identifier
        "date_of_purchase",    # purchase timestamp
        exploded_df["basket.product_id"].alias("product_id"),   # product identifier 
        exploded_df["basket.price"].alias("price")    # product price 
    )

    # Join with products and customers
    joined_df = (
        exploded_df
        .join(products_df, "product_id", "left")   # add product info (category, name, etc.)
        .join(customers_df, "customer_id", "left") # add customer info (loyalty_score, etc.)
    )

    # Create temporary SQL view so we can query using Spark SQL syntax

    joined_df.createOrReplaceTempView("transactions_full")

    # 1️ Top 5 spending customers
    top5_spenders = spark.sql("""
        SELECT customer_id, SUM(price) AS total_spent
        FROM transactions_full
        GROUP BY customer_id
        ORDER BY total_spent DESC
        LIMIT 5
    """)
    print("\n=== Top 5 Spending Customers ===")
    top5_spenders.show()

    # 2️ Top 5 best-selling product categories
    top5_categories = spark.sql("""
        SELECT product_category, COUNT(*) AS total_sold
        FROM transactions_full
        GROUP BY product_category
        ORDER BY total_sold DESC
        LIMIT 5
    """)
    print("\n=== Top 5 Best-Selling Product Categories ===")
    top5_categories.show()

    # 3️ Top 10 dates with most sales
    top10_dates = spark.sql("""
        SELECT date(date_of_purchase) AS purchase_date, COUNT(*) AS total_sales
        FROM transactions_full
        GROUP BY purchase_date
        ORDER BY total_sales DESC
        LIMIT 10
    """)
    print("\n=== Top 10 Dates with Most Sales ===")
    top10_dates.show()

    # 4️ Bottom 10 customers (least transactions)
    bottom10_customers = spark.sql("""
        SELECT customer_id, COUNT(*) AS txn_count
        FROM transactions_full
        GROUP BY customer_id
        ORDER BY txn_count ASC
        LIMIT 10
    """)
    print("\n=== Bottom 10 Customers (Least Transactions) ===")
    bottom10_customers.show()

    # Save results
    os.makedirs(output_location, exist_ok=True)    # Create output directory if not exists

    # Save each DataFrame to its respective folder inside output_location

    top5_spenders.write.mode("overwrite").csv(output_location + "/top5_spenders", header=True)
    top5_categories.write.mode("overwrite").csv(output_location + "/top5_categories", header=True)
    top10_dates.write.mode("overwrite").csv(output_location + "/top10_dates", header=True)
    bottom10_customers.write.mode("overwrite").csv(output_location + "/bottom10_customers", header=True)

# Helper: Get latest transaction date (example utility)
def get_latest_transaction_date(spark: SparkSession):

    """
    Returns the most recent transaction date from the raw_transactions table.
    """
    result = spark.sql("""SELECT MAX(date_of_purchase) AS date_of_purchase FROM raw_transactions""").collect()[0]
    return result.date_of_purchase

# Helper: Convert datetime to YYYY-MM-DD string

def to_canonical_date_str(date_to_transform):
    """
    Converts a datetime object to a standard YYYY-MM-DD string.
    """
    return date_to_transform.strftime('%Y-%m-%d')

# Main Program Execution

if __name__ == "__main__":
    spark_session = (
        SparkSession.builder
                    .master("local[2]")  # Run locally using 2 cores
                    .appName("DataTest") # Name of the Spark app
                    .config("spark.executorEnv.PYTHONHASHSEED", "0") # Ensure deterministic hashing
                    .getOrCreate()
    )

    # Setup command-line argument parser

    parser = argparse.ArgumentParser(description='DataTest')
    parser.add_argument('--customers_location', required=False, default="./input_data/starter/customers.csv")
    parser.add_argument('--products_location', required=False, default="./input_data/starter/products.csv")
    parser.add_argument('--transactions_location', required=False, default="./input_data/starter/transactions/")
    parser.add_argument('--output_location', required=False, default="./output_data/outputs/")
    args = vars(parser.parse_args())

    # Run main transformation logic

    run_transformations(
        spark_session,
        args['customers_location'],
        args['products_location'],
        args['transactions_location'],
        args['output_location']
    )
# Gracefully stop Spark session after execution
    spark_session.stop()