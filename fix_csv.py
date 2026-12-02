import pandas as pd
input_file = "traffic_input.csv"

df = pd.read_csv(input_file)

print("Original shape:", df.shape)

df.to_csv("traffic_input_fixed.csv", index=False, header=False)

print("Fixed CSV saved as traffic_input_fixed.csv")
print("Shape:", df.shape)