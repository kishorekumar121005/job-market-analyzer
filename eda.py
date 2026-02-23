import pandas as pd

# load dataset
df = pd.read_csv("data/jobs.csv")
df = df.drop(columns=['Unnamed: 0'])
# Convert experience level codes to readable labels
experience_map = {
    'EN': 'Entry Level',
    'MI': 'Mid Level',
    'SE': 'Senior Level',
    'EX': 'Executive Level'
}

df['experience_level'] = df['experience_level'].map(experience_map)

print(df['experience_level'].head())
# see first rows
print(df.head())

# check columns & types
print(df.info())
import matplotlib.pyplot as plt

# Top 10 most common job titles
df['job_title'].value_counts().head(10).plot(kind='bar')

plt.title("Top 10 Data Science Job Titles")
plt.xlabel("Job Title")
plt.ylabel("Count")
plt.xticks(rotation=45)

# Salary distribution histogram
plt.figure()

df['salary_in_usd'].plot(kind='hist', bins=30)

plt.title("Salary Distribution (USD)")
plt.xlabel("Salary in USD")
plt.ylabel("Frequency")

# Average salary by experience level
avg_salary_exp = df.groupby('experience_level')['salary_in_usd'].mean()

print(avg_salary_exp)

# Visualization
plt.figure()
avg_salary_exp.plot(kind='bar')

plt.title("Average Salary by Experience Level")
plt.xlabel("Experience Level")
plt.ylabel("Average Salary (USD)")
plt.xticks(rotation=0)

# Convert remote ratio into readable labels
remote_map = {
    0: 'Onsite',
    50: 'Hybrid',
    100: 'Remote'
}

df['remote_ratio'] = df['remote_ratio'].map(remote_map)

# Average salary by remote type
avg_salary_remote = df.groupby('remote_ratio')['salary_in_usd'].mean()

print(avg_salary_remote)

# Visualization
plt.figure()
avg_salary_remote.plot(kind='bar')

plt.title("Average Salary by Work Mode")
plt.xlabel("Work Mode")
plt.ylabel("Average Salary (USD)")
plt.xticks(rotation=0)

from wordcloud import WordCloud

# Combine all job titles into one string
text = " ".join(df['job_title'])

# Create word cloud
wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)

plt.figure(figsize=(10,5))
plt.imshow(wordcloud)
plt.axis('off')
plt.title("Job Title Word Cloud")

plt.show()