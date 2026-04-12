import pandas as pd
import re
import json
import time
import numpy as np
import torch
import os
import threading
def load_data(data_path):
    users = pd.read_csv(data_path + 'users.dat',
                        sep='::', 
                        engine='python', 
                        names=['user_id', 'gender', 'age', 'occupation', 'zip_code'])

    movies = pd.read_csv(data_path + 'movies.dat', 
                        sep='::', 
                        engine='python', 
                        names=['movie_id', 'title', 'genre'],
                        encoding='ISO-8859-1')

    ratings = pd.read_csv(data_path + 'ratings.dat', 
                        sep='::', 
                        engine='python', 
                        names=['user_id', 'movie_id', 'rating', 'timestamp'])

    return users, movies, ratings

def ensure_path(path):
    if not os.path.exists(path):
        os.makedirs(path)

def ensure_file(file_path):
    directory = os.path.dirname(file_path)
    if directory and not os.path.exists(directory):
        os.makedirs(directory)
    
    if not os.path.exists(file_path):
        with open(file_path, 'w') as f:
            pass

def save_txt(content, file_path, mode='w'):
    with open(file_path, mode) as f:
        f.write(content)

def read_txt(file_path):
    with open(file_path, 'r') as f:
        content = f.read()
    return content

class logger:
    def __init__(self, file_name):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        self.log_name = os.path.join(current_dir, 'mylog', f'{file_name}.log')
        ensure_file(self.log_name)
        self.file_name = file_name

    def log(self, content):
        now = time.strftime('[%Y-%m-%d %H:%M:%S]', time.localtime(time.time()))
        content = now + ' ' + content + '\n'
        save_txt(content, self.log_name, 'a')
        print(content, end='')

occupation_dict = {0:  "other",
	  1:  "academic/educator",
	  2:  "artist",
	  3:  "clerical/admin",
	  4:  "college/grad student",
	  5:  "customer service",
	  6:  "doctor/health care",
	  7:  "executive/managerial",
	  8:  "farmer",
	  9:  "homemaker",
	 10:  "K-12 student",
	 11:  "lawyer",
	 12:  "programmer",
	 13:  "retired",
	 14:  "sales/marketing",
	 15:  "scientist",
	 16:  "self-employed",
	 17:  "technician/engineer",
	 18:  "tradesman/craftsman",
	 19:  "unemployed",
	 20:  "writer"
}

age_dict = {1:  "Under 18",
     18:  "18-24",
     25:  "25-34",
     35:  "35-44",
     45:  "45-49",
     50:  "50-55",
     56:  "56+"
}

def extract_year_column(movies_df):
    year_pattern = re.compile(r'\((\d{4})\)$')

    def extract_year(title):
        match = year_pattern.search(title)
        if match:
            return int(match.group(1))
        else:
            return None

    def remove_year_from_title(title):
        return year_pattern.sub('', title).strip()

    movies_df['year'] = movies_df['title'].apply(extract_year)
    movies_df['title'] = movies_df['title'].apply(remove_year_from_title)
    return movies_df


def combine_json(json1, json2, target_file):
    if isinstance(json1, str):
        json1 = read_txt(json1)
        if json1 == '':
            json1 = []
        else:
            json1 = json.loads(json1)
    if isinstance(json2, str):
        json2 = read_txt(json2)
        if json2 == '':
            json2 = []
        else:
            json2 = json.loads(json2)
    json3 = json1 + json2
    save_txt(json.dumps(json3, indent=4), target_file)

def combine_json_cover(json1, json2, target_file):

    if isinstance(json1, str):
        with open(json1, 'r', encoding='utf-8') as f:
            data1 = json.load(f)
    else:
        data1 = json1 
        
    if isinstance(json2, str):
        with open(json2, 'r', encoding='utf-8') as f:
            data2 = json.load(f)
    else:
        data2 = json2
    
    user_data = {}
    for item in data2:
        if isinstance(item, dict) and "user_id" in item:
            user_data[item["user_id"]] = item
    
    for i, item in enumerate(data1):
        if isinstance(item, dict) and "user_id" in item and item["user_id"] in user_data:
            data1[i] = user_data[item["user_id"]]
    save_txt(json.dumps(data1, indent=4), target_file)

def sort_json(file_path, index, converter=int):
    data = read_txt(file_path)
    data = json.loads(data)
    data.sort(key=lambda x: converter(x[index]))
    save_txt(json.dumps(data, indent=4), file_path)

def split_interaction_embedding(feature_name_list, embedding, user_features, item_features):
    user_indices, item_indices, other_indices = [], [], []
    splited_feature_name_list_user = []
    splited_feature_name_list_item = []
    splited_feature_name_list_other = []
    for idx, name in enumerate(feature_name_list):
        if name in user_features:
            user_indices.append(idx)
            splited_feature_name_list_user.append(name)
        elif name in item_features:
            item_indices.append(idx)
            splited_feature_name_list_item.append(name)
        else:
            other_indices.append(idx)
            splited_feature_name_list_other.append(name)

    splited_feature_name_list = {
        'user': splited_feature_name_list_user,
        'item': splited_feature_name_list_item,
        'other': splited_feature_name_list_other
    }

    embedding_user = embedding[:, user_indices, :]
    embedding_item = embedding[:, item_indices, :]
    embedding_other = embedding[:, other_indices, :]

    splited_embedding = {
        'user': embedding_user,
        'item': embedding_item,
        'other': embedding_other
    }

    split_info = {
        'user_indices': user_indices,
        'item_indices': item_indices,
        'other_indices': other_indices,
        'original_columns': feature_name_list
    }

    return splited_feature_name_list, splited_embedding, split_info

def merge_interaction(user_df, item_df, other_df, split_info):
    original_columns = split_info['original_columns']
    merged = pd.DataFrame()
    for col in original_columns:
        if col in user_df.columns:
            merged[col] = user_df[col]
        elif col in item_df.columns:
            merged[col] = item_df[col]
        else:
            merged[col] = other_df[col]
    return merged

def merge_embeddings(user_emb, item_emb, other_emb, split_info):
    user_idx = split_info['user_indices']
    item_idx = split_info['item_indices']
    other_idx = split_info['other_indices']
    num_fields = len(split_info['original_columns'])
    batch_size, _, embed_dim = user_emb.shape
    merged_emb = torch.zeros((batch_size, num_fields, embed_dim), 
                            dtype=user_emb.dtype, 
                            device=user_emb.device)
    merged_emb[:, user_idx, :] = user_emb
    merged_emb[:, item_idx, :] = item_emb
    merged_emb[:, other_idx, :] = other_emb
    return merged_emb

def read_json(path):
    print("Loading json file: ", path)
    with open(path, "r") as f:
        data = json.load(f)
    return data

def save_json(object, path):
    print("Writing json file: ", path)
    with open(path, "w") as fp:
        json.dump(object, fp, indent=4)