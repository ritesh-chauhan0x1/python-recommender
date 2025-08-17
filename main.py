# Python Recommender System Example (main.py)
from sklearn.neighbors import NearestNeighbors
import numpy as np
import random

# Generate random user-item matrix
np.random.seed(42)
users = 10
items = 8
matrix = np.random.randint(1, 6, (users, items))

# Fit model
model = NearestNeighbors(n_neighbors=2, metric='cosine')
model.fit(matrix)

# Recommend for a random user
user_id = random.randint(0, users-1)
user_vector = matrix[user_id].reshape(1, -1)
distances, indices = model.kneighbors(user_vector)

print(f"User {user_id} ratings: {matrix[user_id]}")
print("Most similar users:", indices[0][1:])
print("Distances:", distances[0][1:])

# Recommend items liked by similar users
similar_user = indices[0][1]
recommended_items = np.where(matrix[similar_user] > 3)[0]
print(f"Recommended items for user {user_id}: {recommended_items}")
