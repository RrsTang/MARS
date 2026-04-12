from transformers import AutoTokenizer, AutoModel
import torch
import re
import pickle
import os
from tqdm import tqdm
from FlagEmbedding import BGEM3FlagModel
from tools import *
from sentence_transformers import SentenceTransformer

subsentence_model = SentenceTransformer('BAAI/bge-m3')

model_name = "bert-base-uncased"  
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

def sentence2embedding(input_text, max_length, print_info=False):
    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        padding="max_length"
    )

    with torch.no_grad():
        outputs = model(**inputs)

    all_token_embeddings = outputs.last_hidden_state

    if print_info:
        print(f"嵌入矩阵形状：{all_token_embeddings.shape}")
        tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
        print("完整token序列：", tokens)

    valid_embeddings = all_token_embeddings[0, 1:-1]
    if print_info:
        valid_tokens = tokens[1:-1]
        for token, embedding in zip(valid_tokens, valid_embeddings):
            print(f"Token: {token:8} | 前5维向量值: {embedding[:5].tolist()}...")
    return valid_embeddings

def sentence2embedding_subsentence(input_text):
    embedding = subsentence_model.encode(input_text, normalize_embeddings=True)
    return embedding

def text2embedding(user_sentences_file, item_sentences_file, user_pattern, item_pattern, user_length, item_length, save_path, token2id, redo=False):
    if not redo and os.path.exists(save_path + '/users_sentences_embedding.pkl') and os.path.exists(save_path + '/items_sentences_embedding.pkl'):
        print('用户和物品的文本embedding已存在，直接读取')
        with open(save_path + '/users_sentences_embedding.pkl', 'rb') as f:
            user_id_to_sentence_embedding = pickle.load(f)
        with open(save_path + '/items_sentences_embedding.pkl', 'rb') as f:
            item_id_to_sentence_embedding = pickle.load(f)
        return user_id_to_sentence_embedding, item_id_to_sentence_embedding
    print('开始构建用户和物品的文本embedding')
    
    user_id_to_sentence_embedding = torch.full(
            (len(token2id['user_id']), user_length-2, 768), 
            -1, 
            dtype=torch.float, 
            device='cuda'
        )
    item_id_to_sentence_embedding = torch.full(
            (len(token2id['item_id']), item_length-2, 768), 
            -1, 
            dtype=torch.float, 
            device='cuda'
        )

    with open(user_sentences_file, 'r') as f:
        lines = f.readlines()
        for line in tqdm(lines, desc='处理用户文本'):
            match = user_pattern.search(line.strip())
            if match:
                uid_in_file = match.group(1)
                embedding = sentence2embedding(line.strip(), user_length)
                embedding = torch.tensor(embedding, device='cuda')
                user_id_to_sentence_embedding[token2id['user_id'][uid_in_file]] = embedding

    with open(item_sentences_file, 'r') as f:
        lines = f.readlines()
        for line in tqdm(lines, desc='处理物品文本'):
            match = item_pattern.search(line.strip())
            if match:
                iid_in_file = match.group(1)
                embedding = sentence2embedding(line.strip(), item_length)
                embedding = torch.tensor(embedding, device='cuda')
                item_id_to_sentence_embedding[token2id['item_id'][iid_in_file]] = embedding
    
    with open(save_path + '/users_sentences_embedding.pkl', 'wb') as f:
        pickle.dump(user_id_to_sentence_embedding, f)
    with open(save_path + '/items_sentences_embedding.pkl', 'wb') as f:
        pickle.dump(item_id_to_sentence_embedding, f)
    return user_id_to_sentence_embedding, item_id_to_sentence_embedding

def text2embedding_subsentence(user_sentences_file, item_sentences_file, user_pattern, item_pattern, save_path, token2id, redo=False):
    if not redo and os.path.exists(save_path + '/users_sentences_embedding_one2one.pkl') and os.path.exists(save_path + '/items_sentences_embedding_one2one.pkl'):
        print('用户和物品的文本subsentence_embedding已存在，直接读取')
        with open(save_path + '/users_sentences_embedding_subsentence.pkl', 'rb') as f:
            user_id_to_sentence_embedding = pickle.load(f)
        with open(save_path + '/items_sentences_embedding_subsentence.pkl', 'rb') as f:
            item_id_to_sentence_embedding = pickle.load(f)
        return user_id_to_sentence_embedding, item_id_to_sentence_embedding
    print('开始构建用户和物品的文本embedding')
    
    with open(user_sentences_file, 'r') as f:
        line = f.readline()
        split_line = line.strip().split(',')
        user_length = len(split_line)

    with open(item_sentences_file, 'r') as f:
        line = f.readline()
        split_line = line.strip().split('**')
        item_length = len(split_line)

    user_id_to_sentence_embedding = torch.full(
            (len(token2id['user_id']), user_length, 1024), 
            -1, 
            dtype=torch.float, 
            device='cuda'
        )
    item_id_to_sentence_embedding = torch.full(
            (len(token2id['item_id']), item_length, 1024), 
            -1, 
            dtype=torch.float, 
            device='cuda'
        )

    with open(item_sentences_file, 'r') as f:
        lines = f.readlines()
        for line in tqdm(lines, desc='处理物品文本'):
            match = item_pattern.search(line.strip())
            if match:
                iid_in_file = match.group(1)
                embedding = sentence2embedding_subsentence(line.strip().split('**'))
                embedding = torch.from_numpy(embedding).to('cuda')
                item_id_to_sentence_embedding[token2id['item_id'][iid_in_file]] = embedding

    with open(user_sentences_file, 'r') as f:
        lines = f.readlines()
        for line in tqdm(lines, desc='处理用户文本'):
            match = user_pattern.search(line.strip())
            if match:
                uid_in_file = match.group(1)
                embedding = sentence2embedding_subsentence(line.strip().split(','))
                embedding = torch.from_numpy(embedding).to('cuda')
                user_id_to_sentence_embedding[token2id['user_id'][uid_in_file]] = embedding

    
    with open(save_path + '/users_sentences_embedding_subsentence.pkl', 'wb') as f:
        pickle.dump(user_id_to_sentence_embedding, f)
    with open(save_path + '/items_sentences_embedding_subsentence.pkl', 'wb') as f:
        pickle.dump(item_id_to_sentence_embedding, f)
    return user_id_to_sentence_embedding, item_id_to_sentence_embedding

def text2embedding_one2one(user_sentences_file, item_sentences_file, user_pattern, item_pattern, save_path, token2id, redo=False):
    ensure_path(save_path)
    if not redo and os.path.exists(save_path + '/users_sentences_embedding_one2one.pkl') and os.path.exists(save_path + '/items_sentences_embedding_one2one.pkl'):
        print('用户和物品的文本subsentence_embedding已存在，直接读取')
        with open(save_path + '/users_sentences_embedding_one2one.pkl', 'rb') as f:
            user_id_to_sentence_embedding = pickle.load(f)
        with open(save_path + '/items_sentences_embedding_one2one.pkl', 'rb') as f:
            item_id_to_sentence_embedding = pickle.load(f)
        return user_id_to_sentence_embedding, item_id_to_sentence_embedding
    print('开始构建用户和物品的文本embedding')
    

    user_id_to_sentence_embedding = torch.full(
            (len(token2id['user_id']), 1024), 
            -1, 
            dtype=torch.float, 
            device='cuda'
        )
    item_id_to_sentence_embedding = torch.full(
            (len(token2id['item_id']), 1024), 
            -1, 
            dtype=torch.float, 
            device='cuda'
        )

    with open(item_sentences_file, 'r') as f:
        lines = f.readlines()
        for line in tqdm(lines, desc='处理物品文本'):
            match = item_pattern.search(line.strip())
            if match:
                iid_in_file = match.group(1)
                embedding = sentence2embedding_subsentence(line.strip())
                embedding = torch.from_numpy(embedding).to('cuda')
                item_id_to_sentence_embedding[token2id['item_id'][iid_in_file]] = embedding

    with open(user_sentences_file, 'r') as f:
        lines = f.readlines()
        for line in tqdm(lines, desc='处理用户文本'):
            match = user_pattern.search(line.strip())
            if match:
                uid_in_file = match.group(1)
                embedding = sentence2embedding_subsentence(line.strip())
                embedding = torch.from_numpy(embedding).to('cuda')
                user_id_to_sentence_embedding[token2id['user_id'][uid_in_file]] = embedding

    
    with open(save_path + '/users_sentences_embedding_one2one.pkl', 'wb') as f:
        pickle.dump(user_id_to_sentence_embedding, f)
    with open(save_path + '/items_sentences_embedding_one2one.pkl', 'wb') as f:
        pickle.dump(item_id_to_sentence_embedding, f)
    return user_id_to_sentence_embedding, item_id_to_sentence_embedding