import pandas as pd

fake = pd.read_csv("data/Fake.csv")
real = pd.read_csv("data/True.csv")

# Add labels: 0 = fake, 1 = real
fake['label'] = 0
real['label'] = 1

# Combine title + text into one field for more signal
fake['content'] = fake['title'] + " " + fake['text']
real['content'] = real['title'] + " " + real['text']

# Keep only what we need
fake = fake[['content', 'label']]
real = real[['content', 'label']]

# Combine and shuffle
df = pd.concat([fake, real], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print(df.shape)
print(df.head())
print(df['label'].value_counts())

# Save for next step
df.to_csv("data/prepared.csv", index=False)
print("\nSaved prepared.csv")