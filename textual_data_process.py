import csv
import pandas as pd
import os
from tools import age_dict, occupation_dict
import re

class ml1m():
    def __init__(self):
        pass
    def convert_users_to_sentences(self):
        input_file = './data/ml-1m/aug/ctr_users_all.csv'
        output_file = './data/ml-1m/aug/user_sentences.txt'
        
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        
        df = pd.read_csv(input_file)
        print(f"读取了{len(df)}条用户记录")
        
        sentences = []
        
        for index, row in df.iterrows():
            try:
                gender = 'Male' if row['gender'] == 'M' else 'Female'
                appellation = 'He' if row['gender'] == 'M' else 'She'
                age = age_dict[row['age']]
                occupation = occupation_dict[row['occupation']]
                sentence = f"User ID is {row['user_id']}, gender is {gender}, age is {age}, occupation is {occupation}, "
                sentence += f"favorite genres are {' and '.join(row['favourite_genres'].split('|'))}, "
                sentence += f"favorite directors are {' and '.join(row['favourite_directors'].split('|'))}, "
                sentence += f"favorite language are {' and '.join(row['favourite_languages'].split('|'))}, "
                style_explore = {'High': 'actively', 'Low': 'avoids', 'Medium': 'is open to'}
                sentence += f"{appellation} {style_explore[row['style_exploration_index']]} explore new genres, "
                sentence += f"views for {row['viewing_motivation']}, "
                rating_style = {'Strict': 'critically', 'Tolerant': 'kindly'}
                rating_extremes = {'Extreme': 'extremely', 'Mediocre': 'averagely'}
                sentence += f"rates {rating_style[row['rating_style']]} and {rating_extremes[row['rating_extremes']]}, "
                trend_following = {'Yes': 'would', 'No': 'would not'}
                sentence += f"{trend_following[row['trend_following']]} follow trends."
                sentences.append(sentence)
            except KeyError as e:
                print(f"警告：行 {index} 缺少字段 {e}，跳过此行")
                if index == 0:
                    print(f"CSV文件的实际列名: {', '.join(row.index)}")
        
        with open(output_file, 'w', encoding='utf-8') as f:
            for sentence in sentences:
                f.write(sentence + '\n')
        
        print(f"成功生成{len(sentences)}个文本句子并保存到 {output_file}")
        
        print("\n示例句子:")
        for sentence in sentences[:3]:
            print(sentence)

    def convert_items_to_sentences(self):
        input_file = './data/ml-1m/aug/movies.csv'
        output_file = './data/ml-1m/aug/item_sentences_subsentence.txt'
        os.makedirs(os.path.dirname(output_file), exist_ok=True)

        df = pd.read_csv(input_file)
        print(f"读取了{len(df)}条物品记录")
        
        sentences = []
        
        for index, row in df.iterrows():
            try:
                title = row['title']
                sentence = f"Movie ID is {row['movie_id']}** title is {row['title']}** genre is {' and '.join(row['genre'].split('|'))}** released in {row['year']}** "
                sentence += f"director is {' and '.join(row['director'].split('|'))}** country is {row['country']}** language is {' and '.join(row['language'].split('|'))}** "
                sentence += f"suitable for {row['suitable age groups']} years old** time background is {row['time background']}."
                sentences.append(sentence)
            except KeyError as e:
                print(f"警告：行 {index} 缺少字段 {e}，跳过此行")
                if index == 0:
                    print(f"CSV文件的实际列名: {', '.join(row.index)}")
            except Exception as e:
                print(f"警告：行 {index} 未知错误 {e}, movie_id: {row['movie_id']}")
                raise e
        
        with open(output_file, 'w', encoding='utf-8') as f:
            for sentence in sentences:
                f.write(sentence + '\n')
        
        print(f"成功生成{len(sentences)}个文本句子并保存到 {output_file}")

        print("\n示例句子:")
        for sentence in sentences[:3]:
            print(sentence)

class amazon_baby():
    def __init__(self):
        pass
    def merge_time_ranges(self, time_list):
        pattern = r'(\d+)\s*-\s*(\d+)\s*(month|year)s?|older than (\d+)\s*(year)s?'
        
        parsed = []
        for s in time_list:
            match = re.match(pattern, s)
            if match:
                if match.group(3):
                    start = int(match.group(1))
                    end = int(match.group(2))
                    unit = match.group(3) + 's'
                    parsed.append({'start': start, 'end': end, 'unit': unit, 'type': 'range', 'original': s})
                else:
                    age = int(match.group(4))
                    unit = match.group(5) + 's'
                    parsed.append({'age': age, 'unit': unit, 'type': 'older', 'original': s})
            else:
                parsed.append({'type': 'unknown', 'original': s})

        merged = []
        i = 0
        while i < len(parsed):
            current = parsed[i]
            
            if current['type'] != 'range' or i == len(parsed)-1:
                merged.append(current['original'])
                i += 1
                continue
                
            next_item = parsed[i+1]
            
            if (next_item['type'] == 'range' and
                current['unit'] == next_item['unit'] and
                current['end'] == next_item['start']):
                
                merged_range = f"{current['start']}-{next_item['end']} {current['unit']}"
                merged.append(merged_range)
                i += 2
            else:
                merged.append(current['original'])
                i += 1

        return ', '.join(merged)
    
    def convert_users_to_sentences(self):
        """
        从CSV文件中读取用户信息，并转换为文本句子
        """
        input_file = 'data/amazon-baby/aug/user.csv'
        output_file = 'data/amazon-baby/aug/user_sentences.txt'
        
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        
        df = pd.read_csv(input_file)
        print(f"读取了{len(df)}条用户记录")

        sentences = []
        
        for index, row in df.iterrows():
            try:
                sentence = f"User ID is {row['user_id']}, user's child age can be {self.merge_time_ranges(row['Child Age'].split('|'))}, "
                if row['Child Gender'] == 'Both':
                    sentence += 'boy and girl, '
                else:
                    sentence += f"{row['Child Gender'].lower()}, "
                sentence += f"consumption tier is {row['Consumption Tier']}, price sensitivity is {row['Price Sensitivity']}, "
                sentence += f"material preference is {' and '.join(row['Material Preference'].split('|'))}, functional focus is {' and '.join(row['Functional Focus'].split('|'))}, "
                sentence += f"space adaptation is {row['Space Adaptation']}, parenting expertise is {row['Parenting Expertise']}."
                sentences.append(sentence)
            except KeyError as e:
                print(f"警告：行 {index} 缺少字段 {e}，跳过此行")
                if index == 0:
                    print(f"CSV文件的实际列名: {', '.join(row.index)}")
        
        with open(output_file, 'w', encoding='utf-8') as f:
            for sentence in sentences:
                f.write(sentence + '\n')
        
        print(f"成功生成{len(sentences)}个文本句子并保存到 {output_file}")
        
        print("\n示例句子:")
        for sentence in sentences[:3]:
            print(sentence)

    def convert_items_to_sentences(self):
        input_file = './data/amazon-baby/aug/item.csv'
        output_file = './data/amazon-baby/aug/item_sentences.txt'
        os.makedirs(os.path.dirname(output_file), exist_ok=True)

        df = pd.read_csv(input_file)
        print(f"读取了{len(df)}条物品记录")

        sentences = []
        
        for index, row in df.iterrows():
            try:
                sentence = f"Item ID is {row['item_id']}, title is {row['title']}, suitable age range is {self.merge_time_ranges(row['Age Range'].split('|'))}, "
                if row['Gender Suitability'] == 'Unisex':
                    sentence += 'suitable for boys and girls, '
                else:
                    sentence += f"suitable for {row['Gender Suitability'].lower()}s, "
                sentence += f"material type is {row['Material Type']}, brand tier is {row['Brand Tier']}, "
                sentence += f"size/capacity is {row['Size/Capacity']}, usage scenario is {row['Usage Scenario']}."
                sentences.append(sentence)
            except KeyError as e:
                print(f"警告：行 {index} 缺少字段 {e}，跳过此行")
                if index == 0:
                    print(f"CSV文件的实际列名: {', '.join(row.index)}")
            except Exception as e:
                print(f"警告：行 {index} 未知错误 {e}, item_id: {row['item_id']}, Age Range: {row['Age Range']}")
                raise e
        
        with open(output_file, 'w', encoding='utf-8') as f:
            for sentence in sentences:
                f.write(sentence + '\n')
        
        print(f"成功生成{len(sentences)}个文本句子并保存到 {output_file}")
        
        print("\n示例句子:")
        for sentence in sentences[:3]:
            print(sentence)

if __name__ == "__main__":
    # convertor = ml1m()
    convertor = amazon_baby()
    convertor.convert_users_to_sentences()
    convertor.convert_items_to_sentences()