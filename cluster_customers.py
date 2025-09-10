import pandas as pd
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import matplotlib
from sklearn.cluster import KMeans
import seaborn as sns
matplotlib.use('TkAgg')

#read file
df = pd.read_csv("cluster_customer.csv")

#cleaning and standard
df['order_count'] = df['order_count'].fillna(df['order_count'].median())
df['avg_sales'] = df['avg_sales'].fillna(df['avg_sales'].median())

df['order_count'] = pd.to_numeric(df['order_count'], errors='coerce')
df['avg_sales'] = pd.to_numeric(df['avg_sales'], errors='coerce')


scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[['order_count', 'avg_sales']])

#clusering
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(X_scaled)

plt.figure(figsize=(8,4))
sns.scatterplot(data=df, x='order_count', y='avg_sales', hue='cluster', palette='Set2')
plt.title("KMeans Clustering of Customers")
plt.xlabel("order count")
plt.ylabel("Average Sales")
plt.grid(True, alpha=0.3)
plt.show()

#add new customer
new_customer = pd.DataFrame({'order_count': [8], 'avg_sales': [df['avg_sales'].median()]})

new_customer_scaled = scaler.transform(new_customer)

cluster_label = kmeans.predict(new_customer_scaled)
print("whcih cluster for new cusomer: ", cluster_label[0])