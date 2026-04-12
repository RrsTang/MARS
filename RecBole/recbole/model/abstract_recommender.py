# @Time   : 2020/6/25
# @Author : Shanlei Mu
# @Email  : slmu@ruc.edu.cn

# UPDATE:
# @Time   : 2022/7/16, 2020/8/6, 2020/8/25, 2023/4/24
# @Author : Zhen Tian, Shanlei Mu, Yupeng Hou, Chenglong Ma
# @Email  : chenyuwuxinn@gmail.com, slmu@ruc.edu.cn, houyupeng@ruc.edu.cn, chenglong.m@outlook.com

"""
recbole.model.abstract_recommender
##################################
"""

from logging import getLogger

import numpy as np
import torch
import torch.nn as nn

from recbole.model.layers import FMEmbedding, FMFirstOrderLinear, FLEmbedding
from recbole.utils import ModelType, InputType, FeatureSource, FeatureType, set_color


class AbstractRecommender(nn.Module):
    r"""Base class for all models"""

    def __init__(self):
        self.logger = getLogger()
        super(AbstractRecommender, self).__init__()

    def calculate_loss(self, interaction):
        r"""Calculate the training loss for a batch data.

        Args:
            interaction (Interaction): Interaction class of the batch.

        Returns:
            torch.Tensor: Training loss, shape: []
        """
        raise NotImplementedError

    def predict(self, interaction):
        r"""Predict the scores between users and items.

        Args:
            interaction (Interaction): Interaction class of the batch.

        Returns:
            torch.Tensor: Predicted scores for given users and items, shape: [batch_size]
        """
        raise NotImplementedError

    def full_sort_predict(self, interaction):
        r"""full sort prediction function.
        Given users, calculate the scores between users and all candidate items.

        Args:
            interaction (Interaction): Interaction class of the batch.

        Returns:
            torch.Tensor: Predicted scores for given users and all candidate items,
            shape: [n_batch_users * n_candidate_items]
        """
        raise NotImplementedError

    def other_parameter(self):
        if hasattr(self, "other_parameter_name"):
            return {key: getattr(self, key) for key in self.other_parameter_name}
        return dict()

    def load_other_parameter(self, para):
        if para is None:
            return
        for key, value in para.items():
            setattr(self, key, value)

    def __str__(self):
        """
        Model prints with number of trainable parameters
        """
        model_parameters = filter(lambda p: p.requires_grad, self.parameters())
        params = sum([np.prod(p.size()) for p in model_parameters])
        return (
            super().__str__()
            + set_color("\nTrainable parameters", "blue")
            + f": {params}"
        )


class GeneralRecommender(AbstractRecommender):
    """This is a abstract general recommender. All the general model should implement this class.
    The base general recommender class provide the basic dataset and parameters information.
    """

    type = ModelType.GENERAL

    def __init__(self, config, dataset):
        super(GeneralRecommender, self).__init__()

        # load dataset info
        self.USER_ID = config["USER_ID_FIELD"]
        self.ITEM_ID = config["ITEM_ID_FIELD"]
        self.NEG_ITEM_ID = config["NEG_PREFIX"] + self.ITEM_ID
        self.n_users = dataset.num(self.USER_ID)
        self.n_items = dataset.num(self.ITEM_ID)

        # load parameters info
        self.device = config["device"]


class AutoEncoderMixin(object):
    """This is a common part of auto-encoders. All the auto-encoder models should inherit this class,
    including CDAE, MacridVAE, MultiDAE, MultiVAE, RaCT and RecVAE.
    The base AutoEncoderMixin class provides basic dataset information and rating matrix function.
    """

    def build_histroy_items(self, dataset):
        self.history_item_id, self.history_item_value, _ = dataset.history_item_matrix()
        self.history_item_id = self.history_item_id.to(self.device)
        self.history_item_value = self.history_item_value.to(self.device)

    def get_rating_matrix(self, user):
        r"""Get a batch of user's feature with the user's id and history interaction matrix.

        Args:
            user (torch.LongTensor): The input tensor that contains user's id, shape: [batch_size, ]

        Returns:
            torch.FloatTensor: The user's feature of a batch of user, shape: [batch_size, n_items]
        """
        # Following lines construct tensor of shape [B,n_items] using the tensor of shape [B,H]
        col_indices = self.history_item_id[user].flatten()
        row_indices = torch.arange(user.shape[0]).repeat_interleave(
            self.history_item_id.shape[1], dim=0
        )
        rating_matrix = torch.zeros(1, device=self.device).repeat(
            user.shape[0], self.n_items
        )
        rating_matrix.index_put_(
            (row_indices, col_indices), self.history_item_value[user].flatten()
        )
        return rating_matrix


class SequentialRecommender(AbstractRecommender):
    """
    This is a abstract sequential recommender. All the sequential model should implement This class.
    """

    type = ModelType.SEQUENTIAL

    def __init__(self, config, dataset):
        super(SequentialRecommender, self).__init__()

        # load dataset info
        self.USER_ID = config["USER_ID_FIELD"]
        self.ITEM_ID = config["ITEM_ID_FIELD"]
        self.ITEM_SEQ = self.ITEM_ID + config["LIST_SUFFIX"]
        self.ITEM_SEQ_LEN = config["ITEM_LIST_LENGTH_FIELD"]
        self.POS_ITEM_ID = self.ITEM_ID
        self.NEG_ITEM_ID = config["NEG_PREFIX"] + self.ITEM_ID
        self.max_seq_length = config["MAX_ITEM_LIST_LENGTH"]
        self.n_items = dataset.num(self.ITEM_ID)

        # load parameters info
        self.device = config["device"]

    def gather_indexes(self, output, gather_index):
        """Gathers the vectors at the specific positions over a minibatch"""
        gather_index = gather_index.view(-1, 1, 1).expand(-1, -1, output.shape[-1])
        output_tensor = output.gather(dim=1, index=gather_index)
        return output_tensor.squeeze(1)

    def get_attention_mask(self, item_seq, bidirectional=False):
        """Generate left-to-right uni-directional or bidirectional attention mask for multi-head attention."""
        attention_mask = item_seq != 0
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)  # torch.bool
        if not bidirectional:
            extended_attention_mask = torch.tril(
                extended_attention_mask.expand((-1, -1, item_seq.size(-1), -1))
            )
        extended_attention_mask = torch.where(extended_attention_mask, 0.0, -10000.0)
        return extended_attention_mask


class KnowledgeRecommender(AbstractRecommender):
    """This is a abstract knowledge-based recommender. All the knowledge-based model should implement this class.
    The base knowledge-based recommender class provide the basic dataset and parameters information.
    """

    type = ModelType.KNOWLEDGE

    def __init__(self, config, dataset):
        super(KnowledgeRecommender, self).__init__()

        # load dataset info
        self.USER_ID = config["USER_ID_FIELD"]
        self.ITEM_ID = config["ITEM_ID_FIELD"]
        self.NEG_ITEM_ID = config["NEG_PREFIX"] + self.ITEM_ID
        self.ENTITY_ID = config["ENTITY_ID_FIELD"]
        self.RELATION_ID = config["RELATION_ID_FIELD"]
        self.HEAD_ENTITY_ID = config["HEAD_ENTITY_ID_FIELD"]
        self.TAIL_ENTITY_ID = config["TAIL_ENTITY_ID_FIELD"]
        self.NEG_TAIL_ENTITY_ID = config["NEG_PREFIX"] + self.TAIL_ENTITY_ID
        self.n_users = dataset.num(self.USER_ID)
        self.n_items = dataset.num(self.ITEM_ID)
        self.n_entities = dataset.num(self.ENTITY_ID)
        self.n_relations = dataset.num(self.RELATION_ID)

        # load parameters info
        self.device = config["device"]


class ContextRecommender(AbstractRecommender):
    """这是一个抽象的上下文感知推荐器。所有上下文感知模型都应该实现这个类。
    基础的上下文感知推荐器类提供了特征字段的基本嵌入功能，并且还包含了特征字段的一阶部分。
    """

    type = ModelType.CONTEXT  # 模型类型为上下文感知
    input_type = InputType.POINTWISE  # 输入类型为逐点（点对点）

    def __init__(self, config, dataset):
        """初始化函数，用于设置推荐器的基本配置和数据集相关参数。
        
        参数:
            config (dict): 配置文件，包含模型的超参数和配置项。
            dataset (Dataset): 数据集对象，包含数据集的相关信息。
        """
        super(ContextRecommender, self).__init__()  # 调用父类的初始化函数

        # 获取数据集中用户、用户ID、项目、项目ID等特征字段的名称
        self.field_names = dataset.fields(
            source=[
                FeatureSource.INTERACTION,
                FeatureSource.USER,
                FeatureSource.USER_ID,
                FeatureSource.ITEM,
                FeatureSource.ITEM_ID,
            ]
        )
        self.LABEL = config["LABEL_FIELD"]  # 标签字段名称
        self.embedding_size = config["embedding_size"]  # 嵌入向量的维度
        self.device = config["device"]  # 模型运行的设备（如CPU或GPU）
        self.double_tower = config["double_tower"]  # 是否使用双塔结构
        self.numerical_features = config["numerical_features"]  # 数值特征字段
        if self.double_tower is None:
            self.double_tower = False  # 如果未配置双塔结构，默认关闭
        self.token_field_names = []  # 存储TOKEN类型的特征字段名称
        self.token_field_dims = []  # 存储TOKEN类型的特征字段维度
        self.float_field_names = []  # 存储FLOAT类型的特征字段名称
        self.float_field_dims = []  # 存储FLOAT类型的特征字段维度
        self.token_seq_field_names = []  # 存储TOKEN_SEQ类型的特征字段名称
        self.token_seq_field_dims = []  # 存储TOKEN_SEQ类型的特征字段维度
        self.float_seq_field_names = []  # 存储FLOAT_SEQ类型的特征字段名称
        self.float_seq_field_dims = []  # 存储FLOAT_SEQ类型的特征字段维度
        self.num_feature_field = 0  # 特征字段的总数

        # 如果使用双塔结构，分别处理用户和项目的特征字段
        if self.double_tower:
            self.user_field_names = dataset.fields(
                source=[FeatureSource.USER, FeatureSource.USER_ID]
            )  # 获取用户相关的特征字段名称
            self.item_field_names = dataset.fields(
                source=[FeatureSource.ITEM, FeatureSource.ITEM_ID]
            )  # 获取项目相关的特征字段名称
            self.field_names = self.user_field_names + self.item_field_names  # 合并用户和项目的特征字段
            self.user_token_field_num = 0  # 用户TOKEN类型的特征字段数量
            self.user_float_field_num = 0  # 用户FLOAT类型的特征字段数量
            self.user_token_seq_field_num = 0  # 用户TOKEN_SEQ类型的特征字段数量
            # 遍历用户特征字段，统计不同类型特征字段的数量
            for field_name in self.user_field_names:
                if dataset.field2type[field_name] == FeatureType.TOKEN:
                    self.user_token_field_num += 1
                elif dataset.field2type[field_name] == FeatureType.TOKEN_SEQ:
                    self.user_token_seq_field_num += 1
                else:
                    self.user_float_field_num += 1
            self.item_token_field_num = 0  # 项目TOKEN类型的特征字段数量
            self.item_float_field_num = 0  # 项目FLOAT类型的特征字段数量
            self.item_token_seq_field_num = 0  # 项目TOKEN_SEQ类型的特征字段数量
            # 遍历项目特征字段，统计不同类型特征字段的数量
            for field_name in self.item_field_names:
                if dataset.field2type[field_name] == FeatureType.TOKEN:
                    self.item_token_field_num += 1
                elif dataset.field2type[field_name] == FeatureType.TOKEN_SEQ:
                    self.item_token_seq_field_num += 1
                else:
                    self.item_float_field_num += 1
        # 遍历所有特征字段，根据类型进行分类，并统计特征字段的总数
        for field_name in self.field_names:
            if field_name == self.LABEL:
                continue  # 跳过标签字段
            if dataset.field2type[field_name] == FeatureType.TOKEN:
                self.token_field_names.append(field_name)  # 记录TOKEN类型的特征字段名称
                self.token_field_dims.append(dataset.num(field_name))  # 记录TOKEN类型的特征字段维度
            elif dataset.field2type[field_name] == FeatureType.TOKEN_SEQ:
                self.token_seq_field_names.append(field_name)  # 记录TOKEN_SEQ类型的特征字段名称
                self.token_seq_field_dims.append(dataset.num(field_name))  # 记录TOKEN_SEQ类型的特征字段维度
            elif (
                dataset.field2type[field_name] == FeatureType.FLOAT
                and field_name in self.numerical_features
            ):
                self.float_field_names.append(field_name)  # 记录FLOAT类型的特征字段名称
                self.float_field_dims.append(dataset.num(field_name))  # 记录FLOAT类型的特征字段维度
            elif (
                dataset.field2type[field_name] == FeatureType.FLOAT_SEQ
                and field_name in self.numerical_features
            ):
                self.float_seq_field_names.append(field_name)  # 记录FLOAT_SEQ类型的特征字段名称
                self.float_seq_field_dims.append(dataset.num(field_name))  # 记录FLOAT_SEQ类型的特征字段维度
            else:
                continue

            self.num_feature_field += 1  # 统计特征字段的总数

        # 如果有TOKEN类型的特征字段，初始化其嵌入表
        if len(self.token_field_dims) > 0:
            self.token_field_offsets = np.array(
                (0, *np.cumsum(self.token_field_dims)[:-1]), dtype=np.long
            )  # 计算TOKEN类型字段的偏移量
            self.token_embedding_table = FMEmbedding(
                self.token_field_dims, self.token_field_offsets, self.embedding_size
            )  # 初始化TOKEN类型字段的嵌入表

        # 如果有FLOAT类型的特征字段，初始化其嵌入表
        if len(self.float_field_dims) > 0:
            self.float_field_offsets = np.array(
                (0, *np.cumsum(self.float_field_dims)[:-1]), dtype=np.long
            )  # 计算FLOAT类型字段的偏移量
            self.float_embedding_table = FLEmbedding(
                self.float_field_dims, self.float_field_offsets, self.embedding_size
            )  # 初始化FLOAT类型字段的嵌入表

        # 如果有TOKEN_SEQ类型的特征字段，初始化其嵌入表
        if len(self.token_seq_field_dims) > 0:
            self.token_seq_embedding_table = nn.ModuleList()
            for token_seq_field_dim in self.token_seq_field_dims:
                self.token_seq_embedding_table.append(
                    nn.Embedding(token_seq_field_dim, self.embedding_size)
                )  # 初始化每个TOKEN_SEQ类型字段的嵌入表

        # 如果有FLOAT_SEQ类型的特征字段，初始化其嵌入表
        if len(self.float_seq_field_dims) > 0:
            self.float_seq_embedding_table = nn.ModuleList()
            for float_seq_field_dim in self.float_seq_field_dims:
                self.float_seq_embedding_table.append(
                    nn.Embedding(float_seq_field_dim, self.embedding_size)
                )  # 初始化每个FLOAT_SEQ类型字段的嵌入表

        # 初始化一阶线性层
        self.first_order_linear = FMFirstOrderLinear(config, dataset)

    def embed_float_fields(self, float_fields):
        """嵌入FLOAT类型特征列

        Args:
            float_fields (torch.FloatTensor): 输入的密集张量，shape为[batch_size, num_float_field]

        Returns:
            torch.FloatTensor: 返回FLOAT类型列的嵌入张量
        """
        # 输入Tensor的shape: [batch_size, num_float_field]
        if float_fields is None:
            # 如果输入为空，返回None
            return None
        # 通过嵌入表处理输入张量，输出shape为[batch_size, num_float_field, embed_dim]
        float_embedding = self.float_embedding_table(float_fields)

        # 返回嵌入后的张量
        return float_embedding

    def embed_float_seq_fields(self, float_seq_fields, mode="mean"):
        """Embed the float feature columns

        Args:
            float_seq_fields (torch.LongTensor): The input tensor. shape of [batch_size, seq_len]
            mode (str): How to aggregate the embedding of feature in this field. default=mean

        Returns:
            torch.FloatTensor: The result embedding tensor of token sequence columns.
        """
        # input is a list of Tensor shape of [batch_size, seq_len, 2]
        fields_result = []
        for i, float_seq_field in enumerate(float_seq_fields):
            embedding_table = self.float_seq_embedding_table[i]
            base, index = torch.split(float_seq_field, [1, 1], dim=-1)
            index = index.squeeze(-1)
            mask = index != 0  # [batch_size, seq_len]
            mask = mask.float()
            value_cnt = torch.sum(mask, dim=1, keepdim=True)  # [batch_size, 1]

            float_seq_embedding = base * embedding_table(
                index.long()
            )  # [batch_size, seq_len, embed_dim]

            mask = mask.unsqueeze(2).expand_as(
                float_seq_embedding
            )  # [batch_size, seq_len, embed_dim]
            if mode == "max":
                masked_float_seq_embedding = (
                    float_seq_embedding - (1 - mask) * 1e9
                )  # [batch_size, seq_len, embed_dim]
                result = torch.max(
                    masked_float_seq_embedding, dim=1, keepdim=True
                )  # [batch_size, 1, embed_dim]
            elif mode == "sum":
                masked_float_seq_embedding = float_seq_embedding * mask.float()
                result = torch.sum(
                    masked_float_seq_embedding, dim=1, keepdim=True
                )  # [batch_size, 1, embed_dim]
            else:
                masked_float_seq_embedding = float_seq_embedding * mask.float()
                result = torch.sum(
                    masked_float_seq_embedding, dim=1
                )  # [batch_size, embed_dim]
                eps = torch.FloatTensor([1e-8]).to(self.device)
                result = torch.div(result, value_cnt + eps)  # [batch_size, embed_dim]
                result = result.unsqueeze(1)  # [batch_size, 1, embed_dim]
            fields_result.append(result)
        if len(fields_result) == 0:
            return None
        else:
            return torch.cat(
                fields_result, dim=1
            )  # [batch_size, num_token_seq_field, embed_dim]

    def embed_token_fields(self, token_fields):
        """Embed the token feature columns

        Args:
            token_fields (torch.LongTensor): The input tensor. shape of [batch_size, num_token_field]

        Returns:
            torch.FloatTensor: The result embedding tensor of token columns.
        """
        # input Tensor shape : [batch_size, num_token_field]
        if token_fields is None:
            return None
        # [batch_size, num_token_field, embed_dim]
        token_embedding = self.token_embedding_table(token_fields)

        return token_embedding

    def embed_token_seq_fields(self, token_seq_fields, mode="mean"):
        """Embed the token feature columns

        Args:
            token_seq_fields (torch.LongTensor): The input tensor. shape of [batch_size, seq_len]
            mode (str): How to aggregate the embedding of feature in this field. default=mean

        Returns:
            torch.FloatTensor: The result embedding tensor of token sequence columns.
        """
        # input is a list of Tensor shape of [batch_size, seq_len]
        fields_result = []
        for i, token_seq_field in enumerate(token_seq_fields):
            embedding_table = self.token_seq_embedding_table[i]
            mask = token_seq_field != 0  # [batch_size, seq_len]
            mask = mask.float()
            value_cnt = torch.sum(mask, dim=1, keepdim=True)  # [batch_size, 1]

            token_seq_embedding = embedding_table(
                token_seq_field
            )  # [batch_size, seq_len, embed_dim]

            mask = mask.unsqueeze(2).expand_as(
                token_seq_embedding
            )  # [batch_size, seq_len, embed_dim]
            if mode == "max":
                masked_token_seq_embedding = (
                    token_seq_embedding - (1 - mask) * 1e9
                )  # [batch_size, seq_len, embed_dim]
                result = torch.max(
                    masked_token_seq_embedding, dim=1, keepdim=True
                )  # [batch_size, 1, embed_dim]
            elif mode == "sum":
                masked_token_seq_embedding = token_seq_embedding * mask.float()
                result = torch.sum(
                    masked_token_seq_embedding, dim=1, keepdim=True
                )  # [batch_size, 1, embed_dim]
            else:
                masked_token_seq_embedding = token_seq_embedding * mask.float()
                result = torch.sum(
                    masked_token_seq_embedding, dim=1
                )  # [batch_size, embed_dim]
                eps = torch.FloatTensor([1e-8]).to(self.device)
                result = torch.div(result, value_cnt + eps)  # [batch_size, embed_dim]
                result = result.unsqueeze(1)  # [batch_size, 1, embed_dim]
            fields_result.append(result)
        if len(fields_result) == 0:
            return None
        else:
            return torch.cat(
                fields_result, dim=1
            )  # [batch_size, num_token_seq_field, embed_dim]

    def double_tower_embed_input_fields(self, interaction):
        """Embed the whole feature columns in a double tower way.

        以双塔的方式嵌入所有的特征列。

        Args:
            interaction (Interaction): The input data collection.

            参数:
                interaction (Interaction): 输入的数据集合。

        Returns:
            torch.FloatTensor: The embedding tensor of token sequence columns in the first part.
            torch.FloatTensor: The embedding tensor of float sequence columns in the first part.
            torch.FloatTensor: The embedding tensor of token sequence columns in the second part.
            torch.FloatTensor: The embedding tensor of float sequence columns in the second part.

            返回:
                torch.FloatTensor: 第一部分中token序列列的嵌入张量。
                torch.FloatTensor: 第一部分中float序列列的嵌入张量。
                torch.FloatTensor: 第二部分中token序列列的嵌入张量。
                torch.FloatTensor: 第二部分中float序列列的嵌入张量。

        """
        if not self.double_tower:
            raise RuntimeError(
                "Please check your model hyper parameters and set 'double tower' as True"
            )
        # 检查是否启用了双塔模式，如果没有则抛出异常

        # 将输入数据集合进行嵌入操作，返回稀疏嵌入和稠密嵌入
        sparse_embedding, dense_embedding = self.embed_input_fields(interaction)

        # 处理稠密嵌入
        if dense_embedding is not None:
            # 将稠密嵌入分割为用户和物品的稠密嵌入
            first_dense_embedding, second_dense_embedding = torch.split(
                dense_embedding,
                [self.user_float_field_num, self.item_float_field_num],
                dim=1,
            )
        else:
            first_dense_embedding, second_dense_embedding = None, None

        # 处理稀疏嵌入
        if sparse_embedding is not None:
            # 定义分割的尺寸列表，包含用户token序列、物品token序列、用户token和物品token的字段数量
            sizes = [
                self.user_token_seq_field_num,
                self.item_token_seq_field_num,
                self.user_token_field_num,
                self.item_token_field_num,
            ]
            # 将稀疏嵌入按尺寸分割为用户token序列、物品token序列、用户token和物品token的嵌入
            (
                first_token_seq_embedding,
                second_token_seq_embedding,
                first_token_embedding,
                second_token_embedding,
            ) = torch.split(sparse_embedding, sizes, dim=1)
            # 将用户token序列和用户token的嵌入拼接成第一部分的稀疏嵌入
            first_sparse_embedding = torch.cat(
                [first_token_seq_embedding, first_token_embedding], dim=1
            )
            # 将物品token序列和物品token的嵌入拼接成第二部分的稀疏嵌入
            second_sparse_embedding = torch.cat(
                [second_token_seq_embedding, second_token_embedding], dim=1
            )
        else:
            first_sparse_embedding, second_sparse_embedding = None, None

        # 返回第一部分的稀疏嵌入、第一部分的稠密嵌入、第二部分的稀疏嵌入、第二部分的稠密嵌入
        return (
            first_sparse_embedding,
            first_dense_embedding,
            second_sparse_embedding,
            second_dense_embedding,
        )

    # 函数作用：将稀疏嵌入和稠密嵌入拼接在一起，生成最终的嵌入表示。
    def concat_embed_input_fields(self, interaction):
        
        # 调用embed_input_fields方法，获取稀疏嵌入(sparse_embedding)和稠密嵌入(dense_embedding)
        sparse_embedding, dense_embedding = self.embed_input_fields(interaction)

        # 初始化一个空列表，用于存储所有嵌入
        all_embeddings = []
        
        # 如果稀疏嵌入不为空，将其添加到all_embeddings列表中
        if sparse_embedding is not None:
            all_embeddings.append(sparse_embedding)
        
        # 如果稠密嵌入不为空且其维度为3，将其添加到all_embeddings列表中
        if dense_embedding is not None and len(dense_embedding.shape) == 3:
            all_embeddings.append(dense_embedding)
        
        # 将所有嵌入在dim=1维度上拼接，返回拼接后的结果
        # 输出形状为 [batch_size, num_field, embed_dim]
        return torch.cat(all_embeddings, dim=1)

    def embed_input_fields(self, interaction):
        """Embed the whole feature columns.

        Args:
            interaction (Interaction): The input data collection.

        Returns:
            torch.FloatTensor: The embedding tensor of token sequence columns.
            torch.FloatTensor: The embedding tensor of float sequence columns.
        """
        # print(f"包含字段: {interaction.columns}")
        # print(f"float fields: {self.float_field_names}")
        # print(f"float seq fields: {self.float_seq_field_names}")
        # print(f"token fields: {self.token_field_names}")
        # print(f"token seq fields: {self.token_seq_field_names}")

        feature_name_list = []

        # 初始化一个空列表，用于存储浮点型字段的值
        float_fields = []
        # 遍历所有浮点型字段的名称
        for field_name in self.float_field_names:
            feature_name_list.append(field_name)
            # 检查当前字段的维度是否为3
            if len(interaction[field_name].shape) == 3:
                # 如果是，直接添加到float_fields列表中
                float_fields.append(interaction[field_name])
            else:
                # 否则，在第二个维度上增加一个维度，然后添加到float_fields列表中
                float_fields.append(interaction[field_name].unsqueeze(1))
        # 如果float_fields列表不为空
        if len(float_fields) > 0:
            # 将float_fields列表中的所有张量在第一维度上拼接在一起，形成一个新的张量
            float_fields = torch.cat(
                float_fields, dim=1
            )  # [batch_size, num_float_field, 2]
        else:
            # 否则，将float_fields设置为None
            float_fields = None
        # 对浮点型字段进行嵌入处理，得到浮点型字段的嵌入张量
        # [batch_size, num_float_field] or [batch_size, num_float_field, embed_dim] or None
        float_fields_embedding = self.embed_float_fields(float_fields)

        # 初始化一个空列表，用于存储浮点型序列字段的值
        float_seq_fields = []
        # 遍历所有浮点型序列字段的名称
        for field_name in self.float_seq_field_names:
            feature_name_list.append(field_name)
            # 将当前字段的值添加到float_seq_fields列表中
            float_seq_fields.append(interaction[field_name])
        # 对浮点型序列字段进行嵌入处理，得到浮点型序列字段的嵌入张量
        float_seq_fields_embedding = self.embed_float_seq_fields(float_seq_fields)

        # 如果浮点型字段的嵌入张量为None
        if float_fields_embedding is None:
            # 将浮点型序列字段的嵌入张量作为稠密嵌入张量
            dense_embedding = float_seq_fields_embedding
        else:
            # 如果浮点型序列字段的嵌入张量为None
            if float_seq_fields_embedding is None:
                # 将浮点型字段的嵌入张量作为稠密嵌入张量
                dense_embedding = float_fields_embedding
            else:
                # 否则，将浮点型序列字段和浮点型字段的嵌入张量在第一维度上拼接在一起，作为稠密嵌入张量
                dense_embedding = torch.cat(
                    [float_seq_fields_embedding, float_fields_embedding], dim=1
                )

        # 初始化一个空列表，用于存储标记字段的值
        token_fields = []
        # 遍历所有标记字段的名称
        for field_name in self.token_field_names:
            feature_name_list.append(field_name)
            # 在第二个维度上增加一个维度，然后添加到token_fields列表中
            token_fields.append(interaction[field_name].unsqueeze(1))

        # print('-----------------')
        # import pickle
        # with open('id_token_map/id2token.pkl', 'rb') as f:
        #     id2token = pickle.load(f)
        # print(f"interaction: {interaction.columns}")
        # user_id = id2token['user_id'][interaction['user_id'].cpu().numpy()[0]]
        # item_id = id2token['item_id'][interaction['item_id'].cpu().numpy()[0]]
        # title = id2token['title'][interaction['title'].cpu().numpy()[0]]
        # print(f"user_id: {user_id}, item_id: {item_id}, title: {title}")
        # print('-----------------')

        # 如果token_fields列表不为空
        if len(token_fields) > 0:
            # 将token_fields列表中的所有张量在第一维度上拼接在一起，形成一个新的张量
            token_fields = torch.cat(
                token_fields, dim=1
            )  # [batch_size, num_token_field, 2]
        else:
            # 否则，将token_fields设置为None
            token_fields = None
        # 对标记字段进行嵌入处理，得到标记字段的嵌入张量
        # [batch_size, num_token_field, embed_dim] or None
        token_fields_embedding = self.embed_token_fields(token_fields)

        # 初始化一个空列表，用于存储标记序列字段的值
        token_seq_fields = []
        # 遍历所有标记序列字段的名称
        for field_name in self.token_seq_field_names:
            feature_name_list.append(field_name)
            # 将当前字段的值添加到token_seq_fields列表中
            token_seq_fields.append(interaction[field_name])
        # 对标记序列字段进行嵌入处理，得到标记序列字段的嵌入张量
        # [batch_size, num_token_seq_field, embed_dim] or None
        token_seq_fields_embedding = self.embed_token_seq_fields(token_seq_fields)

        # 如果标记字段的嵌入张量为None
        if token_fields_embedding is None:
            # 将标记序列字段的嵌入张量作为稀疏嵌入张量
            sparse_embedding = token_seq_fields_embedding
        else:
            # 如果标记序列字段的嵌入张量为None
            if token_seq_fields_embedding is None:
                # 将标记字段的嵌入张量作为稀疏嵌入张量
                sparse_embedding = token_fields_embedding
            else:
                # 否则，将标记序列字段和标记字段的嵌入张量在第一维度上拼接在一起，作为稀疏嵌入张量
                sparse_embedding = torch.cat(
                    [token_seq_fields_embedding, token_fields_embedding], dim=1
                )

        # sparse_embedding shape: [batch_size, num_token_seq_field+num_token_field, embed_dim] or None
        # dense_embedding shape: [batch_size, num_float_field, 2] or [batch_size, num_float_field, embed_dim] or None
        # 返回稀疏嵌入张量和稠密嵌入张量
        return sparse_embedding, dense_embedding