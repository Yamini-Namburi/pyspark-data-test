import argparse
import os
from pyspark.sql import SparkSession, DataFrame, functions as F

def read_input_data(
    spark: SparkSession,
    customers_location: str,
    products_location: str,
    transactions_location: str,
) -> tuple[DataFrame, DataFrame, DataFrame]:

    customers_df = spark.read.csv(customers_location, header=True)
    products_df = spark.read.csv(products_location, header=True)
    transactions_df = spark.read.json(transactions_location, multiLine=True)

    return customers_df, products_df, transactions_df


def run_transformations(
    spark: SparkSession,
    customers_location: str,
    products_location: str,
    transactions_location: str,
    output_location: str
):
    customers_df, products_df, transactions_df = read_input_data(
        spark,
        customers_location,
        products_location,
        transactions_location
    )

    # Flatten basket items
    exploded_df = transactions_df.withColumn("basket", F.explode("basket"))
    exploded_df = exploded_df.select(
        "customer_id",
        "date_of_purchase",
        exploded_df["basket.product_id"].alias("product_id"),
        exploded_df["basket.price"].alias("price")
    )

    # Join with products and customers
    joined_df = (
        exploded_df
        .join(products_df, "product_id", "left")
        .join(customers_df, "customer_id", "left")
    )

    joined_df.createOrReplaceTempView("transactions_full")

    # 1️⃣ Top 5 spending customers
    top5_spenders = spark.sql("""
        SELECT customer_id, SUM(price) AS total_spent
        FROM transactions_full
        GROUP BY customer_id
        ORDER BY total_spent DESC
        LIMIT 5
    """)
    print("\n=== Top 5 Spending Customers ===")
    top5_spenders.show()

    # 2️⃣ Top 5 best-selling product categories
    top5_categories = spark.sql("""
        SELECT product_category, COUNT(*) AS total_sold
        FROM transactions_full
        GROUP BY product_category
        ORDER BY total_sold DESC
        LIMIT 5
    """)
    print("\n=== Top 5 Best-Selling Product Categories ===")
    top5_categories.show()

    # 3️⃣ Top 10 dates with most sales
    top10_dates = spark.sql("""
        SELECT date(date_of_purchase) AS purchase_date, COUNT(*) AS total_sales
        FROM transactions_full
        GROUP BY purchase_date
        ORDER BY total_sales DESC
        LIMIT 10
    """)
    print("\n=== Top 10 Dates with Most Sales ===")
    top10_dates.show()

    # 4️⃣ Bottom 10 customers (least transactions)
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
    os.makedirs(output_location, exist_ok=True)
    top5_spenders.write.mode("overwrite").csv(output_location + "/top5_spenders", header=True)
    top5_categories.write.mode("overwrite").csv(output_location + "/top5_categories", header=True)
    top10_dates.write.mode("overwrite").csv(output_location + "/top10_dates", header=True)
    bottom10_customers.write.mode("overwrite").csv(output_location + "/bottom10_customers", header=True)


def get_latest_transaction_date(spark: SparkSession):
    result = spark.sql("""SELECT MAX(date_of_purchase) AS date_of_purchase FROM raw_transactions""").collect()[0]
    return result.date_of_purchase


def to_canonical_date_str(date_to_transform):
    return date_to_transform.strftime('%Y-%m-%d')


if __name__ == "__main__":
    spark_session = (
        SparkSession.builder
                    .master("local[2]")
                    .appName("DataTest")
                    .config("spark.executorEnv.PYTHONHASHSEED", "0")
                    .getOrCreate()
    )

    parser = argparse.ArgumentParser(description='DataTest')
    parser.add_argument('--customers_location', required=False, default="./input_data/starter/customers.csv")
    parser.add_argument('--products_location', required=False, default="./input_data/starter/products.csv")
    parser.add_argument('--transactions_location', required=False, default="./input_data/starter/transactions/")
    parser.add_argument('--output_location', required=False, default="./output_data/outputs/")
    args = vars(parser.parse_args())

    run_transformations(
        spark_session,
        args['customers_location'],
        args['products_location'],
        args['transactions_location'],
        args['output_location']
    )

    spark_session.stop()
