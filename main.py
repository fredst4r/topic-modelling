#!/usr/bin/env python3

# Import libraries
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from hdbscan import HDBSCAN
from umap.umap_ import UMAP
from bertopic import BERTopic
from bertopic.representation import TextGeneration
from bertopic.vectorizers import ClassTfidfTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from sentence_transformers import SentenceTransformer
import psutil
import torch
import argparse
import configparser
import plotly as go
import re

# Argument parser for CLI data input
parser = argparse.ArgumentParser(description='Read a CSV file.')
parser.add_argument('-f', '--file', type=str, required=True, help='Path to the input CSV file')

# Parse arguments
args = parser.parse_args()

# Read CSV file
messages_df = pd.read_csv(args.file)

# Print the first few rows of the DataFrame to verify
print(messages_df.head())

def read_config():
    config = configparser.ConfigParser()
    config.read('config.ini')

    if 'Topic_Modelling' not in config:
        raise ValueError("Missing 'Topic_Modelling' section in the config file.")

    nr_topics = config['Topics'].getint('nr_topics')
    set_device = config['Topics'].get('device')
    n_neighbors=  config['Topics'].getint('n_neighbors')
    n_components= config['Topics'].getint('n_components')
    min_cluster_size = config['Topics'].getint('min_cluster_size')

    return nr_topics, set_device, n_neighbors, n_components, min_cluster_size

nr_topics, set_device, n_neighbors, n_components, min_cluster_size = read_config()

# Get the memory usage in GB
memory_info = psutil.virtual_memory()
total_memory = memory_info.total / (1024 ** 3)
available_memory = memory_info.available / (1024 ** 3)
used_memory = memory_info.used / (1024 ** 3)

print(f"Total Memory: {total_memory:.2f} GB")
print(f"Available Memory: {available_memory:.2f} GB")
print(f"Used Memory: {used_memory:.2f} GB")

# Empty the cache
torch.cuda.empty_cache()
print("Cache emptied...")

# Set the device to based on the user input of using the GPU, CPU, or MPS
def set_device(device: str):
    if device == "GPU":
        device = 0
    elif device == "MPS":
        device = torch.device("mps") if torch.backends.mps.is_available() else "cpu"
    elif device == "CPU":
        device = "cpu"
    else:
        device = -1
    return

# Initialise Mistral Model and Establish Pipeline
tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-Nemo-Instruct-2407")
model = AutoModelForCausalLM.from_pretrained("mistralai/Mistral-Nemo-Instruct-2407")

pipe = pipeline(
    task='text-generation',
    model=model,
    tokenizer=tokenizer,
    device=set_device(set_device)
)

prompt = """<|system|>You are a helpful, respectful and honest assistant for labeling and summarising topics.</s>
<|user|>
I have a topic that contains the following documents:
[DOCUMENTS]

The topic is described by the following keywords: '[KEYWORDS]'.

Based on the information above, please provide a <20 word English title for this topic followed by a <50 word
    summary, in English, of this topic in the following format:
    Title: <topic title>
    Summary: <summary>

    This topic title must be distinct from the previously found topics here: [FOUND_TOPICS]</s>
<|assistant|>"""

# Initialise BERTopic Model and Set Parameters
vectorizer_model = CountVectorizer(ngram_range=(1, 3), stop_words='english')
embedding_model = SentenceTransformer('intfloat/multilingual-e5-large', device=set_device)
ctfidf_model = ClassTfidfTransformer(reduce_frequent_words=True)
umap_model = UMAP(n_neighbors=5, 
                n_components=5, 
                min_dist=0.0, 
                metric='cosine',
                init='random', 
                random_state=42)
hdbscan_model = HDBSCAN(
                min_cluster_size=10,
                metric="euclidean",
                cluster_selection_method= "eom",
                prediction_data=False)

# Text Generation Model with Mistral Nemo
nemo = TextGeneration(
    pipe,
    prompt=prompt
    )
representation_model = {'Nemo': nemo}

# Set the number of topics
nr_topics = 10

# Initialise BERTopic Model
topic_model = BERTopic(
    nr_topics=nr_topics,
    language="multilingual",
    vectorizer_model=vectorizer_model,
    ctfidf_model=ctfidf_model,
    representation_model=representation_model,
    umap_model=umap_model,
    hdbscan_model=hdbscan_model,
    verbose=True)

# Fit the BERTopic model
topics, _ = model.fit_transform(messages_df['message'])

# Get topic information and sort by topic frequency (size) to get the top 10 topics
topic_info = model.get_topic_info()

## Define clean_prompt_output function to extract title and summary
def clean_prompt_output(output):
    if isinstance(output, list):
        output = ' '.join(output)
    # Extract title and summary using regex
    title_match = re.search(r'Title:\s*(.*)', output)
    summary_match = re.search(r'Summary:\s*(.*)', output)
    title = title_match.group(1) if title_match else ''
    summary = summary_match.group(1) if summary_match else ''
    # Remove '**' characters
    title = title.replace('**', '').strip()
    summary = summary.replace('**', '').strip()
    return title, summary

# Apply the modified cleaning function to the 'Representation' column
topic_info[['Title', 'Summary']] = topic_info['Representation'].apply(lambda x: pd.Series(clean_prompt_output(x)))

# Drop 'Representation' and 'Representative_Docs' columns
topic_info.drop('Representation', axis=1, inplace=True)
topic_info.drop('Representative_Docs', axis=1, inplace=True)

# Ensure the Topic column starts from 1
topic_info['Topic'] = topic_info['Topic'] + 2

# Ensure 'Title' and 'Summary' columns are strings
topic_info['Title'] = topic_info['Title'].astype(str)
topic_info['Summary'] = topic_info['Summary'].astype(str)

# Sort the topics by Count in descending order
topic_info = topic_info.sort_values(by='Count', ascending=False).reset_index(drop=True)

# Reassign the Topic IDs based on the new order
topic_info['Topic'] = topic_info.index + 1

# Add a percentage count to the 'Count' column
topic_info['Count'] = (topic_info['Count'] / len(messages_df) * 100).round(2).astype(str) + '% (' + topic_info['Count'].astype(str) + ' messages)'

# Create Plotly table for top 10 topics
fig = go.Figure(data=[go.Table(
    columnorder = [1,2,3,4,5],
    columnwidth = [40,50,200,250],
    header=dict(values=['Topic', 'Count', 'Title', 'Summary'],
                fill_color='#A9A9A9',
                line_color='#D3D3D3',
                font=dict(family='Effra',color='white', size=14),
                align='center'),
    cells=dict(values=[topic_info.Topic, topic_info.Count, topic_info.Title, topic_info.Summary],
               fill_color='#A9A9A9',
               line_color='#D3D3D3',
               font=dict(family='Effra',color='white', size=10),
               align=['center','center','left','left','left'],
               height=30))
])

fig.update_layout(height=900, width=850)
fig.show()

# Remove the 'Name' column
topic_info.drop('Name', axis=1, inplace=True)

# Save the table  to a PNG file and topic information to a CSV file
topic_info.to_csv('topic_modelling_results.csv', index=False, encoding='utf-8')
