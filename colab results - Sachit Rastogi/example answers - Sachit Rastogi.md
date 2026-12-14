# Example answers - Pandas Docs RAG

## How do I calculate a 7-day moving average of daily sales?

Sources: timedelta_range, period_range, DataFrame.last

```python
import pandas as pd

# Assuming 'sales_data' is your DataFrame containing daily sales data
moving_avg_sales = sales_data['sales'].rolling(window=7).mean()
print(moving_avg_sales)
```

## How do I remove repeated rows from my data?

Sources: DataFrame.duplicated, DataFrame.drop_duplicates, Series.drop_duplicates

To remove duplicate rows from your DataFrame, you can use the `drop_duplicates` function. Here's how you can do it:

```python
df = pd.DataFrame({
    'brand': ['Yum Yum', 'Yum Yum', 'Indomie', 'Indomie', 'Indomie'],
    'style': ['cup', 'cup', 'cup', 'pack', 'pack'],
    'rating': [4, 4, 3.5, 15, 5]
})

# Remove duplicates without keeping order
result = df.drop_duplicates()

print(result)
```

This code snippet demonstrates removing all duplicates from the DataFrame `df`, leaving only the first occurrence of each row that appears more than once across all columns.

## How do I split customers into four groups with an equal number of people in each?

Sources: cut

To split customers into four groups with an equal number of people in each using pandas, you can use the `pd.qcut()` function which discretizes numeric variables into equally sized bins based on quantiles. Here's how you can do it:

```python
import pandas as pd

# Assuming df is your DataFrame and 'customer_age' is the column you want to categorize
grouped_customers = pd.qcut(df['customer_age'], q=4, labels=False)

print(grouped_customers)
```

This code will create a new column named `'grouped_customers'` where each customer is assigned to one of four groups defined by the quartiles of their age.
