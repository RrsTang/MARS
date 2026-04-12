# @Time   : 2020/6/28
# @Author : Yupeng Hou
# @Email  : houyupeng@ruc.edu.cn

# UPDATE:
# @Time   : 2022/7/8, 2021/12/18 2021/7/14 2021/7/1, 2020/11/10
# @Author : Zhen Tian, Yupeng Hou, Xingyu Pan, Yushuo Chen, Juyong Jiang
# @Email  : chenyuwuxinn@gmail.com, houyupeng@ruc.edu.cn, xy_pan@foxmail.com, chenyushuo@ruc.edu.cn, csjuyongjiang@gmail.com

"""
recbole.data.dataset
##########################
"""

import copy
import pickle
import os
import yaml
from collections import Counter, defaultdict
from logging import getLogger

import numpy as np
import pandas as pd
import torch
import torch.nn.utils.rnn as rnn_utils
from scipy.sparse import coo_matrix
from recbole.data.interaction import Interaction
from recbole.utils import (
    FeatureSource,
    FeatureType,
    get_local_time,
    set_color,
    ensure_dir,
)
from recbole.utils.url import (
    decide_download,
    download_url,
    extract_zip,
    makedirs,
    rename_atomic_files,
)


class Dataset(torch.utils.data.Dataset):
    """ 
    :class:`Dataset` 类用于在内存中存储原始数据集。
    它提供了许多用于数据预处理的实用功能，例如 k-core 数据过滤和缺失值插补。
    特征以 :class:`pandas.DataFrame` 的形式存储在 :class:`~recbole.data.dataset.dataset.Dataset` 中。
    通用模型和上下文感知模型都可以使用此类。

    通过调用方法 :meth:`~recbole.data.dataset.dataset.Dataset.build`，它将根据 :class:`~recbole.config.eval_setting.EvalSetting` 将数据集处理为 DataLoaders。

    Args:
        config (Config): 全局配置对象。

    Attributes:
        dataset_name (str): 数据集的名称。

        dataset_path (str): 数据集的本地文件路径。

        field2type (dict): 字典，将特征名称 (str) 映射到其类型 (:class:`~recbole.utils.enum_type.FeatureType`)。

        field2source (dict): 字典，将特征名称 (str) 映射到其来源 (:class:`~recbole.utils.enum_type.FeatureSource`)。
            特别地，如果特征是从参数 ``additional_feat_suffix`` 加载的，其来源为 str 类型，
            即其本地文件的后缀（也是参数 ``additional_feat_suffix`` 中写入的后缀）。

        field2id_token (dict): 字典，将特征名称 (str) 映射到一个 :class:`np.ndarray`，该数组存储了该特征的原始标记。
            例如，如果 ``test`` 是一个标记特征，``token_a`` 被重新映射为 1，``token_b`` 被重新映射为 2。
            那么 ``field2id_token['test'] = ['[PAD]', 'token_a', 'token_b']``。（注意，0 始终是标记特征的填充值。）

        field2token_id (dict): 字典，将特征名称 (str) 映射到一个字典，该字典存储了该特征的标记重映射表。
            例如，如果 ``test`` 是一个标记特征，``token_a`` 被重新映射为 1，``token_b`` 被重新映射为 2。
            那么 ``field2token_id['test'] = {'[PAD]': 0, 'token_a': 1, 'token_b': 2}``。
            （注意，0 始终是标记特征的填充值。）

        field2seqlen (dict): 字典，将特征名称 (str) 映射到其序列长度 (int)。
            对于序列特征，它们的长度可以在配置中设置，或设置为该特征的最大序列长度。
            对于标记和浮点特征，它们的长度为 1。

        uid_field (str or None): 与 ``config['USER_ID_FIELD']`` 相同。

        iid_field (str or None): 与 ``config['ITEM_ID_FIELD']`` 相同。

        label_field (str or None): 与 ``config['LABEL_FIELD']`` 相同。

        time_field (str or None): 与 ``config['TIME_FIELD']`` 相同。

        inter_feat (:class:`Interaction`): 内部数据结构，存储交互特征。
            它从 ``.inter`` 文件中加载。

        user_feat (:class:`Interaction` or None): 内部数据结构，存储用户特征。
            如果存在，它从 ``.user`` 文件中加载。

        item_feat (:class:`Interaction` or None): 内部数据结构，存储项目特征。
            如果存在，它从 ``.item`` 文件中加载。

        feat_name_list (list): 包含所有特征名称 (:class:`str`) 的列表，包括附加特征。
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.dataset_name = config["dataset"]
        self.logger = getLogger()
        self._from_scratch()

    def _from_scratch(self):
        """加载数据集并从零开始处理。
        首先初始化属性，然后从原子文件中加载数据，最后对数据集进行预处理。
        """
        # 使用调试日志记录开始加载数据集的信息，并设置颜色为绿色以便区分
        self.logger.debug(set_color(f"Loading {self.__class__} from scratch.", "green"))
        # 获取预置的配置信息
        self._get_preset()
        # 从配置文件中获取字段信息
        self._get_field_from_config()
        # 根据数据集名称和路径加载数据
        self._load_data(self.dataset_name, self.dataset_path)
        # 初始化别名（alias）信息
        self._init_alias()
        # 对加载的数据进行预处理
        self._data_processing()

    def _get_preset(self):
        """初始化数据集内部有用的属性。
        该方法用于设置数据集的基本路径和字段映射相关的字典。
        """
        # 设置数据集的路径，从配置文件中读取"data_path"对应的值
        self.dataset_path = self.config["data_path"]

        # 初始化字段到数据类型的映射字典
        self.field2type = {}
        # 初始化字段到数据来源的映射字典
        self.field2source = {}
        # 初始化字段到ID与Token的映射字典
        self.field2id_token = {}
        # 初始化字段到Token与ID的映射字典
        self.field2token_id = {}
        # 初始化字段到桶数量的映射字典（用于离散值分桶）
        self.field2bucketnum = {}
        # 初始化字段到序列长度的映射字典
        self.field2seqlen = {}
        # 初始化字段别名字典
        self.alias = {}
        # 初始化预加载的权重字典
        self._preloaded_weight = {}
        # 从配置文件中读取基准文件名列表
        self.benchmark_filename_list = self.config["benchmark_filename"]

    def _get_field_from_config(self):
        """
        初始化常见的字段名称。
        从配置文件中读取并设置用户ID字段、物品ID字段、标签字段和时间字段。
        """
        # 从配置文件中获取用户ID字段的名称
        self.uid_field = self.config["USER_ID_FIELD"]
        # 从配置文件中获取物品ID字段的名称
        self.iid_field = self.config["ITEM_ID_FIELD"]
        # 从配置文件中获取标签字段的名称
        self.label_field = self.config["LABEL_FIELD"]
        # 从配置文件中获取时间字段的名称
        self.time_field = self.config["TIME_FIELD"]

        # 检查用户ID字段和物品ID字段是否同时设置或同时不设置
        # 如果两者中只有一个为None，则抛出错误
        if (self.uid_field is None) ^ (self.iid_field is None):
            raise ValueError(
                "USER_ID_FIELD and ITEM_ID_FIELD need to be set at the same time or not set at the same time."
            )

        # 使用调试日志输出用户ID字段和物品ID字段的值
        self.logger.debug(set_color("uid_field", "blue") + f": {self.uid_field}")
        self.logger.debug(set_color("iid_field", "blue") + f": {self.iid_field}")

    def _data_processing(self):
        """Data preprocessing, including:

        - Data filtering
        - Remap ID
        - Missing value imputation
        - Normalization
        - Preloading weights initialization
        """
        self.feat_name_list = self._build_feat_name_list()
        if self.benchmark_filename_list is None:
            self._data_filtering()

        self._remap_ID_all()
        self._user_item_feat_preparation()
        self._fill_nan()
        self._set_label_by_threshold()
        self._normalize()
        self._discretization()
        self._preload_weight_matrix()

    def _data_filtering(self):
        """Data filtering

        - Filter missing user_id or item_id
        - Remove duplicated user-item interaction
        - Value-based data filtering
        - Remove interaction by user or item
        - K-core data filtering

        Note:
            After filtering, feats(``DataFrame``) has non-continuous index,
            thus :meth:`~recbole.data.dataset.dataset.Dataset._reset_index` will reset the index of feats.
        """
        self._filter_nan_user_or_item()
        self._remove_duplication()
        self._filter_by_field_value()
        self._filter_inter_by_user_or_item()
        self._filter_by_inter_num()
        self._reset_index()

    def _build_feat_name_list(self):
        """Feat list building.

        Any feat loaded by Dataset can be found in ``feat_name_list``

        Returns:
            built feature name list.

        Note:
            Subclasses can inherit this method to add new feat.
        """
        feat_name_list = [
            feat_name
            for feat_name in ["inter_feat", "user_feat", "item_feat"]
            if getattr(self, feat_name, None) is not None
        ]
        if self.config["additional_feat_suffix"] is not None:
            for suf in self.config["additional_feat_suffix"]:
                if getattr(self, f"{suf}_feat", None) is not None:
                    feat_name_list.append(f"{suf}_feat")
        return feat_name_list

    def _get_download_url(self, url_file, allow_none=False):
        current_path = os.path.dirname(os.path.realpath(__file__))
        with open(
            os.path.join(current_path, f"../../properties/dataset/{url_file}.yaml")
        ) as f:
            dataset2url = yaml.load(f.read(), Loader=self.config.yaml_loader)

        if self.dataset_name in dataset2url:
            url = dataset2url[self.dataset_name]
            return url
        elif allow_none:
            return None
        else:
            raise ValueError(
                f"Neither [{self.dataset_path}] exists in the device "
                f"nor [{self.dataset_name}] a known dataset name."
            )

    def _download(self):
        if self.config["local_rank"] == 0:
            url = self._get_download_url("url")
            self.logger.info(
                f"Prepare to download dataset [{self.dataset_name}] from [{url}]."
            )

            if decide_download(url):
                makedirs(self.dataset_path)
                path = download_url(url, self.dataset_path)
                extract_zip(path, self.dataset_path)
                os.unlink(path)

                basename = os.path.splitext(os.path.basename(path))[0]
                rename_atomic_files(self.dataset_path, basename, self.dataset_name)

                self.logger.info("Downloading done.")
            else:
                self.logger.info("Stop download.")
                exit(-1)
            torch.distributed.barrier()
        else:
            torch.distributed.barrier()

    def _load_data(self, token, dataset_path):
        """加载数据集的相关特征。
        首先加载交互特征，然后根据配置加载用户和物品特征（可选），
        最后如果配置了 ``config['additional_feat_suffix']``，则加载额外的特征。

        Args:
            token (str): 数据集名称。
            dataset_path (str): 数据集目录的路径。
        """
        # 检查数据集路径是否存在，如果不存在则下载数据集
        if not os.path.exists(dataset_path):
            self._download()
        
        # 加载交互特征
        self._load_inter_feat(token, dataset_path)
        
        # 加载用户特征，FeatureSource.USER 表示用户特征，"uid_field" 是用户ID字段名
        self.user_feat = self._load_user_or_item_feat(
            token, dataset_path, FeatureSource.USER, "uid_field"
        )
        
        # 加载物品特征，FeatureSource.ITEM 表示物品特征，"iid_field" 是物品ID字段名
        self.item_feat = self._load_user_or_item_feat(
            token, dataset_path, FeatureSource.ITEM, "iid_field"
        )
        
        # 加载额外的特征，如果有配置的话
        self._load_additional_feat(token, dataset_path)

    def _load_inter_feat(self, token, dataset_path):
        """加载交互特征。

        如果 `config['benchmark_filename']` 未设置，从 `.inter` 文件加载交互特征。

        否则，从文件列表中加载交互特征，文件名为 `dataset_name.xxx.inter`，
        其中 `xxx` 来自 `config['benchmark_filename']`。
        加载后，`self.file_size_list` 存储每个交互文件的长度。

        Args:
            token (str): 数据集名称。
            dataset_path (str): 数据集目录的路径。
        """
        # 判断是否设置了 benchmark_filename_list
        if self.benchmark_filename_list is None:
            # 构造交互特征文件的路径
            inter_feat_path = os.path.join(dataset_path, f"{token}.inter")
            # 检查文件是否存在，若不存在则抛出异常
            if not os.path.isfile(inter_feat_path):
                raise ValueError(f"File {inter_feat_path} not exist.")

            # 加载交互特征文件
            inter_feat = self._load_feat(inter_feat_path, FeatureSource.INTERACTION)
            # 记录日志，表示交互特征加载成功
            self.logger.debug(
                f"Interaction feature loaded successfully from [{inter_feat_path}]."
            )
            # 将加载的交互特征赋值给 self.inter_feat
            self.inter_feat = inter_feat
        else:
            # 存储每个子交互文件的长度
            sub_inter_lens = []
            # 存储每个子交互文件的内容
            sub_inter_feats = []
            # 用于记录所有子交互文件中的字段最大长度
            overall_field2seqlen = defaultdict(int)
            # 遍历 benchmark_filename_list 中的每个文件名
            for filename in self.benchmark_filename_list:
                # 构造子交互文件的路径
                file_path = os.path.join(dataset_path, f"{token}.{filename}.inter")
                # 检查文件是否存在，若不存在则抛出异常
                if os.path.isfile(file_path):
                    # 加载子交互文件
                    temp = self._load_feat(file_path, FeatureSource.INTERACTION)
                    # 将加载的子交互文件内容添加到 sub_inter_feats 中
                    sub_inter_feats.append(temp)
                    # 记录当前子交互文件的长度
                    sub_inter_lens.append(len(temp))
                    # 更新字段的最大长度
                    for field in self.field2seqlen:
                        overall_field2seqlen[field] = max(
                            overall_field2seqlen[field], self.field2seqlen[field]
                        )
                else:
                    raise ValueError(f"File {file_path} not exist.")
            # 将所有子交互文件的内容合并为一个 DataFrame
            inter_feat = pd.concat(sub_inter_feats, ignore_index=True)
            # 将合并后的交互特征和子交互文件的长度列表分别赋值给 self.inter_feat 和 self.file_size_list
            self.inter_feat, self.file_size_list = inter_feat, sub_inter_lens
            # 更新字段的最大长度
            self.field2seqlen = overall_field2seqlen

    def _load_user_or_item_feat(self, token, dataset_path, source, field_name):
        """Load user/item features.

        Args:
            token (str): dataset name.
            dataset_path (str): path of dataset dir.
            source (FeatureSource): source of user/item feature.
            field_name (str): ``uid_field`` or ``iid_field``

        Returns:
            pandas.DataFrame: Loaded feature

        Note:
            ``user_id`` and ``item_id`` has source :obj:`~recbole.utils.enum_type.FeatureSource.USER_ID` and
            :obj:`~recbole.utils.enum_type.FeatureSource.ITEM_ID`
        """
        feat_path = os.path.join(dataset_path, f"{token}.{source.value}")
        field = getattr(self, field_name, None)

        if os.path.isfile(feat_path):
            feat = self._load_feat(feat_path, source)
            self.logger.debug(
                f"[{source.value}] feature loaded successfully from [{feat_path}]."
            )
        else:
            feat = None
            self.logger.debug(
                f"[{feat_path}] not found, [{source.value}] features are not loaded."
            )

        if feat is not None and field is None:
            raise ValueError(
                f"{field_name} must be exist if {source.value}_feat exist."
            )
        if feat is not None and field not in feat:
            raise ValueError(
                f"{field_name} must be loaded if {source.value}_feat is loaded."
            )
        if feat is not None:
            feat.drop_duplicates(subset=[field], keep="first", inplace=True)

        if field in self.field2source:
            self.field2source[field] = FeatureSource(source.value + "_id")
        return feat

    def _load_additional_feat(self, token, dataset_path):
        """Load additional features.

        For those additional features, e.g. pretrained entity embedding, user can set them
        as ``config['additional_feat_suffix']``, then they will be loaded and stored in
        :attr:`feat_name_list`. See :doc:`../user_guide/data/data_settings` for details.

        Args:
            token (str): dataset name.
            dataset_path (str): path of dataset dir.
        """
        if self.config["additional_feat_suffix"] is None:
            return
        for suf in self.config["additional_feat_suffix"]:
            if hasattr(self, f"{suf}_feat"):
                raise ValueError(f"{suf}_feat already exist.")
            feat_path = os.path.join(dataset_path, f"{token}.{suf}")
            if os.path.isfile(feat_path):
                feat = self._load_feat(feat_path, suf)
            else:
                raise ValueError(f"Additional feature file [{feat_path}] not found.")
            setattr(self, f"{suf}_feat", feat)

    def _get_load_and_unload_col(self, source):
        """解析 `config['load_col']` 和 `config['unload_col']` 根据 source 进行配置。
        详情请参阅 :doc:`../user_guide/config/data_settings` 关于参数的设置。

        Args:
            source (FeatureSource): 输入文件的来源。

        Returns:
            tuple: 返回解析后的 `load_col` 和 `unload_col`，详情请参阅 :doc:`../user_guide/data/data_args`。
        """
        # 如果 source 是 FeatureSource 类型，则获取其值
        if isinstance(source, FeatureSource):
            source = source.value
        
        # 如果 config['load_col'] 为 None，则 load_col 为 None
        if self.config["load_col"] is None:
            load_col = None
        
        # 如果 source 不在 config['load_col'] 中，则 load_col 为空集合
        elif source not in self.config["load_col"]:
            load_col = set()
        
        # 如果 config['load_col'][source] 为 "*"，则 load_col 为 None
        elif self.config["load_col"][source] == "*":
            load_col = None
        
        # 否则，load_col 为 config['load_col'][source] 的集合
        else:
            load_col = set(self.config["load_col"][source])

        # 如果 config['unload_col'] 不为 None 且 source 在 config['unload_col'] 中
        if (
            self.config["unload_col"] is not None
            and source in self.config["unload_col"]
        ):
            # 则 unload_col 为 config['unload_col'][source] 的集合
            unload_col = set(self.config["unload_col"][source])
        else:
            # 否则 unload_col 为 None
            unload_col = None

        # 如果 load_col 和 unload_col 同时存在，则抛出 ValueError 异常
        if load_col and unload_col:
            raise ValueError(
                f"load_col [{load_col}] 和 unload_col [{unload_col}] 不能同时设置。"
            )

        # 打印调试信息，显示 source、load_col 和 unload_col 的值
        self.logger.debug(set_color(f"[{source}]: ", "pink"))
        self.logger.debug(set_color("\t load_col", "blue") + f": [{load_col}]")
        self.logger.debug(set_color("\t unload_col", "blue") + f": [{unload_col}]")
        
        # 返回 load_col 和 unload_col
        return load_col, unload_col

    def _load_feat(self, filepath, source):
        """加载特征数据到 :class:`pandas.DataFrame` 中，并根据特征源设置特征的属性，如类型、源和长度。

        Args:
            filepath (str): 输入文件的路径。
            source (FeatureSource or str): 输入文件的特征源。

        Returns:
            pandas.DataFrame: 加载的特征数据

        Note:
            对于序列特征，``seqlen`` 会被加载，但 DataFrame 中的数据不会被截断。
            只有在调用 :meth:`~_dict_to_interaction` 或 :meth:`~_dataframe_to_interaction` 之后，它们的长度才会被限制。
        """
        # 记录日志，显示正在从指定路径加载特征数据
        self.logger.debug(
            set_color(
                f"Loading feature from [{filepath}] (source: [{source}]).", "green"
            )
        )

        # 获取需要加载和不需要加载的列
        load_col, unload_col = self._get_load_and_unload_col(source)
        # 如果没有需要加载的列，则返回 None
        if load_col == set():
            return None

        # 获取字段分隔符
        field_separator = self.config["field_separator"]
        columns = []  # 用于存储列名
        usecols = []  # 用于存储需要使用的列
        dtype = {}  # 用于存储列的数据类型
        encoding = self.config["encoding"]  # 获取文件编码方式
        # 打开文件并读取第一行（表头）
        with open(filepath, "r", encoding=encoding) as f:
            head = f.readline()[:-1]
        # 遍历表头中的每个字段类型
        for field_type in head.split(field_separator):
            field, ftype = field_type.split(":")  # 分离字段名和字段类型
            try:
                ftype = FeatureType(ftype)  # 将字段类型转换为 FeatureType 枚举
            except ValueError:
                # 如果字段类型不支持，抛出异常
                raise ValueError(f"Type {ftype} from field {field} is not supported.")
            # 如果该字段不在需要加载的列中，跳过
            if load_col is not None and field not in load_col:
                continue
            # 如果该字段在不需要加载的列中，跳过
            if unload_col is not None and field in unload_col:
                continue
            # 如果特征源不是 "link"，则记录字段的源和类型
            if isinstance(source, FeatureSource) or source != "link":
                self.field2source[field] = source
                self.field2type[field] = ftype
                # 如果字段类型不是序列类型，则设置序列长度为 1
                if not ftype.value.endswith("seq"):
                    self.field2seqlen[field] = 1
                # 如果字段类型为浮点数类型，设置分桶数为 2
                if "float" in ftype.value:
                    self.field2bucketnum[field] = 2
            columns.append(field)  # 将字段名加入列名列表
            usecols.append(field_type)  # 将字段类型加入需要使用的列列表
            # 设置字段的数据类型，如果是浮点数类型则为 np.float64，否则为 str
            dtype[field_type] = np.float64 if ftype == FeatureType.FLOAT else str

        # 如果没有加载到任何列，记录警告日志并返回 None
        if len(columns) == 0:
            self.logger.warning(f"No columns has been loaded from [{source}]")
            return None

        # 使用 pandas 读取 CSV 文件
        df = pd.read_csv(
            filepath,
            delimiter=field_separator,  # 设置分隔符
            usecols=usecols,  # 设置需要使用的列
            dtype=dtype,  # 设置数据类型
            encoding=encoding,  # 设置编码方式
            engine="python",  # 使用 python 引擎读取文件
        )
        df.columns = columns  # 设置 DataFrame 的列名

        # 获取序列分隔符
        seq_separator = self.config["seq_separator"]
        # 遍历所有列，处理序列类型的字段
        for field in columns:
            ftype = self.field2type[field]  # 获取字段类型
            if not ftype.value.endswith("seq"):  # 如果字段类型不是序列类型，跳过
                continue
            df[field].fillna(value="", inplace=True)  # 将缺失值填充为空字符串
            if ftype == FeatureType.TOKEN_SEQ:  # 如果字段类型为 TOKEN_SEQ
                # 将字段值分割为 token 序列，并转换为 numpy 数组
                df[field] = [
                    np.array(list(filter(None, _.split(seq_separator))))
                    for _ in df[field].values
                ]
            elif ftype == FeatureType.FLOAT_SEQ:  # 如果字段类型为 FLOAT_SEQ
                # 将字段值分割为浮点数序列，并转换为 numpy 数组
                df[field] = [
                    np.array(list(map(float, filter(None, _.split(seq_separator)))))
                    for _ in df[field].values
                ]
            max_seq_len = max(map(len, df[field].values))  # 计算序列的最大长度
            if self.config["seq_len"] and field in self.config["seq_len"]:  # 如果配置中指定了序列长度
                seq_len = self.config["seq_len"][field]  # 获取配置中的序列长度
                # 截断序列，使其长度不超过配置中指定的序列长度
                df[field] = [
                    seq[:seq_len] if len(seq) > seq_len else seq
                    for seq in df[field].values
                ]
                # 记录字段的实际序列长度
                self.field2seqlen[field] = min(seq_len, max_seq_len)
            else:
                # 记录字段的实际序列长度
                self.field2seqlen[field] = max_seq_len

        return df  # 返回加载的特征数据 DataFrame

    # 函数作用：设置别名（alias），将默认值与配置中的别名合并，并去除重复值
    def _set_alias(self, alias_name, default_value):
        # 从配置中获取指定alias_name对应的别名列表，若未配置则返回空列表
        alias = self.config[f"alias_of_{alias_name}"] or []
        
        # 将默认值与配置中的别名合并，并过滤掉空值（None），将结果转换为NumPy数组
        alias = np.array(list(filter(None, default_value)) + alias)
        
        # 使用NumPy的unique函数获取数组中的唯一值及其对应的索引
        # `return_index=True`表示返回唯一值在原数组中的首次出现的位置索引
        _, idx = np.unique(alias, return_index=True)
        
        # 根据索引对别名数组进行排序，并将排序后的结果存储到self.alias字典中
        self.alias[alias_name] = alias[np.sort(idx)]

    def _init_alias(self):
        """初始化别名设置。
        
        设置用户ID和物品ID的别名，并设置剩余字段。
        具体包括：
        1. 设置用户ID和物品ID的别名。
        2. 检查别名之间的冲突。
        3. 设置剩余的字段。
        """
        # 设置用户ID和物品ID的别名
        self._set_alias("user_id", [self.uid_field])
        self._set_alias("item_id", [self.iid_field])

        # 检查别名之间的冲突
        for alias_name_1, alias_1 in self.alias.items():
            for alias_name_2, alias_2 in self.alias.items():
                # 如果别名名称不同，检查是否有重叠的字段
                if alias_name_1 != alias_name_2:
                    # 计算两个别名的交集
                    intersect = np.intersect1d(alias_1, alias_2, assume_unique=True)
                    # 如果交集不为空，说明存在冲突，抛出异常
                    if len(intersect) > 0:
                        raise ValueError(
                            f"`alias_of_{alias_name_1}` and `alias_of_{alias_name_2}` "
                            f"should not have the same field {list(intersect)}."
                        )

        # 初始化剩余字段为token_like_fields
        self._rest_fields = self.token_like_fields
        for alias_name, alias in self.alias.items():
            # 检查别名中的字段是否都在剩余字段中
            isin = np.isin(alias, self._rest_fields, assume_unique=True)
            # 如果有别名中的字段不在剩余字段中，抛出异常
            if isin.all() is False:
                raise ValueError(
                    f"`alias_of_{alias_name}` should not contain "
                    f"non-token-like field {list(alias[~isin])}."
                )
            # 从剩余字段中移除当前别名中的字段
            self._rest_fields = np.setdiff1d(
                self._rest_fields, alias, assume_unique=True
            )

    def _user_item_feat_preparation(self):
        """Sort :attr:`user_feat` and :attr:`item_feat` by ``user_id`` or ``item_id``.
        Missing values will be filled later.
        """
        if self.user_feat is not None:
            new_user_df = pd.DataFrame({self.uid_field: np.arange(self.user_num)})
            self.user_feat = pd.merge(
                new_user_df, self.user_feat, on=self.uid_field, how="left"
            )
            self.logger.debug(set_color("ordering user features by user id.", "green"))
        if self.item_feat is not None:
            new_item_df = pd.DataFrame({self.iid_field: np.arange(self.item_num)})
            self.item_feat = pd.merge(
                new_item_df, self.item_feat, on=self.iid_field, how="left"
            )
            self.logger.debug(set_color("ordering item features by item id.", "green"))

    def _preload_weight_matrix(self):
        """Transfer preload weight features into :class:`numpy.ndarray` with shape ``[id_token_length]``
        or ``[id_token_length, seqlen]``. See :doc:`../user_guide/data/data_args` for detail arg setting.
        """
        preload_fields = self.config["preload_weight"]
        if preload_fields is None:
            return

        self.logger.debug(f"Preload weight matrix for {preload_fields}.")

        for preload_id_field, preload_value_field in preload_fields.items():
            if preload_id_field not in self.field2source:
                raise ValueError(f"Preload id field [{preload_id_field}] not exist.")
            if preload_value_field not in self.field2source:
                raise ValueError(
                    f"Preload value field [{preload_value_field}] not exist."
                )
            pid_source = self.field2source[preload_id_field]
            pv_source = self.field2source[preload_value_field]
            if pid_source != pv_source:
                raise ValueError(
                    f"Preload id field [{preload_id_field}] is from source [{pid_source}],"
                    f"while preload value field [{preload_value_field}] is from source [{pv_source}], "
                    f"which should be the same."
                )

            id_ftype = self.field2type[preload_id_field]
            value_ftype = self.field2type[preload_value_field]
            if id_ftype != FeatureType.TOKEN:
                raise ValueError(
                    f"Preload id field [{preload_id_field}] should be type token, but is [{id_ftype}]."
                )
            if value_ftype not in {FeatureType.FLOAT, FeatureType.FLOAT_SEQ}:
                self.logger.warning(
                    f"Field [{preload_value_field}] with type [{value_ftype}] is not `float` or `float_seq`, "
                    f"which will not be handled by preload matrix."
                )
                continue

            token_num = self.num(preload_id_field)
            feat = self.field2feats(preload_id_field)[0]
            if value_ftype == FeatureType.FLOAT:
                matrix = np.zeros(token_num)
                matrix[feat[preload_id_field]] = feat[preload_value_field]
            else:
                max_len = self.field2seqlen[preload_value_field]
                matrix = np.zeros((token_num, max_len))
                preload_ids = feat[preload_id_field].values
                preload_values = feat[preload_value_field].to_list()
                for pid, prow in zip(preload_ids, preload_values):
                    length = len(prow)
                    if length <= max_len:
                        matrix[pid, :length] = prow
                    else:
                        matrix[pid] = prow[:max_len]
            self._preloaded_weight[preload_id_field] = matrix

    def _fill_nan(self):
        """Missing value imputation.

        For fields with type :obj:`~recbole.utils.enum_type.FeatureType.TOKEN`, missing value will be filled by
        ``[PAD]``, which indexed as 0.

        For fields with type :obj:`~recbole.utils.enum_type.FeatureType.FLOAT`, missing value will be filled by
        the average of original data.
        """
        self.logger.debug(set_color("Filling nan", "green"))

        for feat_name in self.feat_name_list:
            feat = getattr(self, feat_name)
            for field in feat:
                ftype = self.field2type[field]
                if ftype == FeatureType.TOKEN:
                    feat[field].fillna(value=0, inplace=True)
                elif ftype == FeatureType.FLOAT:
                    feat[field].fillna(value=feat[field].mean(), inplace=True)
                else:
                    dtype = np.int64 if ftype == FeatureType.TOKEN_SEQ else np.float
                    feat[field] = feat[field].apply(
                        lambda x: (
                            np.array([], dtype=dtype) if isinstance(x, float) else x
                        )
                    )

    def _normalize(self):
        """Normalization if ``config['normalize_field']`` or ``config['normalize_all']`` is set.
        See :doc:`../user_guide/data/data_args` for detail arg setting.

        .. math::
            x' = \frac{x - x_{min}}{x_{max} - x_{min}}

        Note:
            Only float-like fields can be normalized.
        """
        if (
            self.config["normalize_field"] is not None
            and self.config["normalize_all"] is True
        ):
            raise ValueError(
                "Normalize_field and normalize_all can't be set at the same time."
            )

        if self.config["normalize_field"]:
            fields = self.config["normalize_field"]
            for field in fields:
                if field not in self.field2type:
                    raise ValueError(f"Field [{field}] does not exist.")
                ftype = self.field2type[field]
                if ftype != FeatureType.FLOAT and ftype != FeatureType.FLOAT_SEQ:
                    self.logger.warning(
                        f"{field} is not a FLOAT/FLOAT_SEQ feat, which will not be normalized."
                    )
        elif self.config["normalize_all"]:
            fields = self.float_like_fields
        else:
            return

        self.logger.debug(set_color("Normalized fields", "blue") + f": {fields}")

        for field in fields:
            for feat in self.field2feats(field):

                def norm(arr):
                    mx, mn = max(arr), min(arr)
                    if mx == mn:
                        self.logger.warning(
                            f"All the same value in [{field}] from [{feat}_feat]."
                        )
                        arr = 1.0
                    else:
                        arr = (arr - mn) / (mx - mn)
                    return arr

                ftype = self.field2type[field]
                if ftype == FeatureType.FLOAT:
                    feat[field] = norm(feat[field].values)
                elif ftype == FeatureType.FLOAT_SEQ:
                    split_point = np.cumsum(feat[field].agg(len))[:-1]
                    feat[field] = np.split(
                        norm(feat[field].agg(np.concatenate)), split_point
                    )

    def _discretization(self):
        """Discretization if ``config['discretization']`` is set.
        See :doc:`../user_guide/data/data_args` for detail arg setting.

        Note:
            Only float-like fields can be discretized.
        """

        dis_info = {}

        if self.config["discretization"]:
            dis_info = self.config["discretization"]

            for field in dis_info.keys():
                if field not in self.field2type:
                    raise ValueError(f"Field [{field}] does not exist.")
                if field not in self.config["numerical_features"]:
                    raise ValueError(f"Field [{field}] must be a numerical feature")
                ftype = self.field2type[field]
                if ftype != FeatureType.FLOAT and ftype != FeatureType.FLOAT_SEQ:
                    self.logger.warning(
                        f"{field} is not a FLOAT/FLOAT_SEQ feat, which will not be normalized."
                    )
                    del dis_info[field]

            self.logger.debug(
                set_color("Normalized fields", "blue") + f": {dis_info.keys()}"
            )

        for field in self.config["numerical_features"]:
            if field in dis_info:
                info = dis_info[field]
                method = info["method"]
                bucket = None
                if method == "ED":
                    if "bucket" in info:
                        bucket = info["bucket"]
                    else:
                        raise ValueError(
                            f"The number of buckets must be set when apply equal discretization."
                        )

                for feat in self.field2feats(field):

                    def disc(arr, method, bucket):
                        if method == "ED":  # Equal Distance/Frequency Discretization.
                            lower, upper = min(arr), max(arr) + 1e-9
                            if upper != lower:
                                arr = np.floor(
                                    (arr - lower) * bucket / (upper - lower) + 1
                                )
                            else:
                                self.logger.warning(
                                    f"All the same value in [{field}] from [{feat}_feat]."
                                )
                                arr = np.ones_like(arr) * bucket

                        elif method == "LD":  # Logarithm Discretization
                            mask = arr > 2
                            x = np.floor(np.log(arr * mask + 1e-9) ** 2 + 1)
                            x = np.where(mask, x, arr)
                            _, arr = np.unique(x, return_inverse=True)
                        else:
                            raise ValueError(f"Method [{method}] does not exist.")

                        return arr, int(max(arr) + 1)

                    ftype = self.field2type[field]
                    if ftype == FeatureType.FLOAT:
                        res, self.field2bucketnum[field] = disc(
                            feat[field].values, method, bucket
                        )
                        ret = np.ones_like(res)
                        feat[field] = np.stack([ret, res], axis=-1).tolist()
                    elif ftype == FeatureType.FLOAT_SEQ:
                        split_point = np.cumsum(feat[field].agg(len))[:-1]
                        res, self.field2bucketnum[field] = disc(
                            feat[field].agg(np.concatenate), method, bucket
                        )
                        ret = np.ones_like(res)
                        res, ret = np.split(res, split_point), np.split(
                            ret, split_point
                        )
                        feat[field] = list(zip(ret, res))
            else:
                for feat in self.field2feats(field):
                    ftype = self.field2type[field]
                    if ftype == FeatureType.FLOAT:
                        feat[field] = np.stack(
                            [feat[field], np.ones_like(feat[field])], axis=-1
                        ).tolist()
                    else:
                        split_point = np.cumsum(feat[field].agg(len))[:-1]
                        res = ret = feat[field].agg(np.concatenate)
                        res = np.ones_like(ret)
                        res, ret = np.split(res, split_point), np.split(
                            ret, split_point
                        )
                        feat[field] = list(zip(ret, res))

    def _filter_nan_user_or_item(self):
        """Filter NaN user_id and item_id"""
        for field, name in zip([self.uid_field, self.iid_field], ["user", "item"]):
            feat = getattr(self, name + "_feat")
            if feat is not None:
                dropped_feat = feat.index[feat[field].isnull()]
                if len(dropped_feat):
                    self.logger.warning(
                        f"In {name}_feat, line {list(dropped_feat + 2)}, {field} do not exist, so they will be removed."
                    )
                    feat.drop(feat.index[dropped_feat], inplace=True)
            if field is not None:
                dropped_inter = self.inter_feat.index[self.inter_feat[field].isnull()]
                if len(dropped_inter):
                    self.logger.warning(
                        f"In inter_feat, line {list(dropped_inter + 2)}, {field} do not exist, so they will be removed."
                    )
                    self.inter_feat.drop(
                        self.inter_feat.index[dropped_inter], inplace=True
                    )

    def _remove_duplication(self):
        """Remove duplications in inter_feat.

        如果 :attr:`self.config['rm_dup_inter']` 不是 ``None``，则移除重复的用户-物品交互记录。

        注意：
            在移除重复的用户-物品交互记录之前，如果存在 :attr:`time_field`，则会将 :attr:`inter_feat`
            按照 :attr:`time_field` 升序排列。
        """
        # 获取配置中指定的保留策略（保留第一个、最后一个或不保留重复项）
        keep = self.config["rm_dup_inter"]
        
        # 如果配置为 None，则直接返回，不进行去重操作
        if keep is None:
            return
        
        # 检查是否已加载用户ID字段和物品ID字段
        self._check_field("uid_field", "iid_field")

        # 如果存在时间字段，按时间字段升序排列交互记录
        if self.time_field in self.inter_feat:
            self.inter_feat.sort_values(
                by=[self.time_field], ascending=True, inplace=True
            )
            # 记录日志，通知交互记录已按时间字段升序排列
            self.logger.info(
                f"Records in original dataset have been sorted by value of [{self.time_field}] in ascending order."
            )
        else:
            # 如果不存在时间字段，记录警告日志，说明去重策略可能无意义
            self.logger.warning(
                f"Timestamp field has not been loaded or specified, "
                f"thus strategy [{keep}] of duplication removal may be meaningless."
            )
        
        # 移除用户-物品交互记录中的重复项，保留指定的记录（第一个或最后一个）
        self.inter_feat.drop_duplicates(
            subset=[self.uid_field, self.iid_field], keep=keep, inplace=True
        )

    def _filter_by_inter_num(self):
        """Filter by number of interaction.

        The interval of the number of interactions can be set, and only users/items whose number
        of interactions is in the specified interval can be retained.
        See :doc:`../user_guide/data/data_args` for detail arg setting.

        Note:
            Lower bound of the interval is also called k-core filtering, which means this method
            will filter loops until all the users and items has at least k interactions.
        """
        if self.uid_field is None or self.iid_field is None:
            return

        user_inter_num_interval = self._parse_intervals_str(
            self.config["user_inter_num_interval"]
        )
        item_inter_num_interval = self._parse_intervals_str(
            self.config["item_inter_num_interval"]
        )

        if user_inter_num_interval is None and item_inter_num_interval is None:
            return

        user_inter_num = (
            Counter(self.inter_feat[self.uid_field].values)
            if user_inter_num_interval
            else Counter()
        )
        item_inter_num = (
            Counter(self.inter_feat[self.iid_field].values)
            if item_inter_num_interval
            else Counter()
        )

        while True:
            ban_users = self._get_illegal_ids_by_inter_num(
                field=self.uid_field,
                feat=self.user_feat,
                inter_num=user_inter_num,
                inter_interval=user_inter_num_interval,
            )
            ban_items = self._get_illegal_ids_by_inter_num(
                field=self.iid_field,
                feat=self.item_feat,
                inter_num=item_inter_num,
                inter_interval=item_inter_num_interval,
            )

            if len(ban_users) == 0 and len(ban_items) == 0:
                break

            if self.user_feat is not None:
                dropped_user = self.user_feat[self.uid_field].isin(ban_users)
                self.user_feat.drop(self.user_feat.index[dropped_user], inplace=True)

            if self.item_feat is not None:
                dropped_item = self.item_feat[self.iid_field].isin(ban_items)
                self.item_feat.drop(self.item_feat.index[dropped_item], inplace=True)

            dropped_inter = pd.Series(False, index=self.inter_feat.index)
            user_inter = self.inter_feat[self.uid_field]
            item_inter = self.inter_feat[self.iid_field]
            dropped_inter |= user_inter.isin(ban_users)
            dropped_inter |= item_inter.isin(ban_items)

            user_inter_num -= Counter(user_inter[dropped_inter].values)
            item_inter_num -= Counter(item_inter[dropped_inter].values)

            dropped_index = self.inter_feat.index[dropped_inter]
            self.logger.debug(f"[{len(dropped_index)}] dropped interactions.")
            self.inter_feat.drop(dropped_index, inplace=True)

    def _get_illegal_ids_by_inter_num(
        self, field, feat, inter_num, inter_interval=None
    ):
        """Given inter feat, return illegal ids, whose inter num out of [min_num, max_num]

        Args:
            field (str): field name of user_id or item_id.
            feat (pandas.DataFrame): interaction feature.
            inter_num (Counter): interaction number counter.
            inter_interval (list, optional): the allowed interval(s) of the number of interactions.
                                              Defaults to ``None``.

        Returns:
            set: illegal ids, whose inter num out of inter_intervals.
        """
        self.logger.debug(
            set_color("get_illegal_ids_by_inter_num", "blue")
            + f": field=[{field}], inter_interval=[{inter_interval}]"
        )

        if inter_interval is not None:
            if len(inter_interval) > 1:
                self.logger.warning(
                    f"More than one interval of interaction number are given!"
                )

        ids = {
            id_
            for id_ in inter_num
            if not self._within_intervals(inter_num[id_], inter_interval)
        }

        if feat is not None:
            min_num = inter_interval[0][1] if inter_interval else -1
            for id_ in feat[field].values:
                if inter_num[id_] < min_num:
                    ids.add(id_)
        self.logger.debug(f"[{len(ids)}] illegal_ids_by_inter_num, field=[{field}]")
        return ids

    def _parse_intervals_str(self, intervals_str):
        """Given string of intervals, return the list of endpoints tuple, where a tuple corresponds to an interval.

        Args:
            intervals_str (str): the string of intervals, such as "(0,1];[3,4)".

        Returns:
            list of endpoint tuple, such as [('(', 0, 1.0 , ']'), ('[', 3.0, 4.0 , ')')].
        """
        if intervals_str is None:
            return None

        endpoints = []
        for endpoint_pair_str in str(intervals_str).split(";"):
            endpoint_pair_str = endpoint_pair_str.strip()
            left_bracket, right_bracket = endpoint_pair_str[0], endpoint_pair_str[-1]
            endpoint_pair = endpoint_pair_str[1:-1].split(",")
            if not (
                len(endpoint_pair) == 2
                and left_bracket in ["(", "["]
                and right_bracket in [")", "]"]
            ):
                self.logger.warning(f"{endpoint_pair_str} is an illegal interval!")
                continue

            left_point, right_point = float(endpoint_pair[0]), float(endpoint_pair[1])
            if left_point > right_point:
                self.logger.warning(f"{endpoint_pair_str} is an illegal interval!")

            endpoints.append((left_bracket, left_point, right_point, right_bracket))
        return endpoints

    def _within_intervals(self, num, intervals):
        """return Ture if the num is in the intervals.

        Note:
            return true when the intervals is None.
        """
        result = True
        for i, (left_bracket, left_point, right_point, right_bracket) in enumerate(
            intervals
        ):
            temp_result = num >= left_point if left_bracket == "[" else num > left_point
            temp_result &= (
                num <= right_point if right_bracket == "]" else num < right_point
            )
            result = temp_result if i == 0 else result | temp_result
        return result

    def _filter_by_field_value(self):
        """Filter features according to its values."""

        val_intervals = (
            {} if self.config["val_interval"] is None else self.config["val_interval"]
        )
        self.logger.debug(set_color("drop_by_value", "blue") + f": val={val_intervals}")

        for field, interval in val_intervals.items():
            if field not in self.field2type:
                raise ValueError(f"Field [{field}] not defined in dataset.")

            if self.field2type[field] in {FeatureType.FLOAT, FeatureType.FLOAT_SEQ}:
                field_val_interval = self._parse_intervals_str(interval)
                for feat in self.field2feats(field):
                    feat.drop(
                        feat.index[
                            ~self._within_intervals(
                                feat[field].values, field_val_interval
                            )
                        ],
                        inplace=True,
                    )
            else:  # token-like field
                for feat in self.field2feats(field):
                    feat.drop(feat.index[~feat[field].isin(interval)], inplace=True)

    def _reset_index(self):
        """Reset index for all feats in :attr:`feat_name_list`."""
        for feat_name in self.feat_name_list:
            feat = getattr(self, feat_name)
            if feat.empty:
                raise ValueError(
                    "Some feat is empty, please check the filtering settings."
                )
            feat.reset_index(drop=True, inplace=True)

    def _del_col(self, feat, field):
        """Delete columns

        Args:
            feat (pandas.DataFrame or Interaction): the feat contains field.
            field (str): field name to be dropped.
        """
        self.logger.debug(f"Delete column [{field}].")
        if isinstance(feat, Interaction):
            feat.drop(column=field)
        else:
            feat.drop(columns=field, inplace=True)
        for dct in [
            self.field2id_token,
            self.field2token_id,
            self.field2seqlen,
            self.field2source,
            self.field2type,
        ]:
            if field in dct:
                del dct[field]

    def _filter_inter_by_user_or_item(self):
        """Remove interaction in inter_feat which user or item is not in user_feat or item_feat."""
        if self.config["filter_inter_by_user_or_item"] is not True:
            return

        remained_inter = pd.Series(True, index=self.inter_feat.index)

        if self.user_feat is not None:
            remained_uids = self.user_feat[self.uid_field].values
            remained_inter &= self.inter_feat[self.uid_field].isin(remained_uids)

        if self.item_feat is not None:
            remained_iids = self.item_feat[self.iid_field].values
            remained_inter &= self.inter_feat[self.iid_field].isin(remained_iids)

        self.inter_feat.drop(self.inter_feat.index[~remained_inter], inplace=True)

    def _set_label_by_threshold(self):
        """Generate 0/1 labels according to value of features.

        根据 ``config['threshold']``，将特征值低于阈值的行标记为负标签（0），
        其他行标记为正标签（1）。
        详见 :doc:`../user_guide/data/data_args` 中的详细参数设置。

        注意：
            ``config['threshold']`` 的键是字段名。
            在生成标签后，该字段将被删除。
        """
        # 获取配置中的阈值
        threshold = self.config["threshold"]
        if threshold is None:
            return  # 如果未设置阈值，直接返回

        # 记录日志，表示正在根据阈值设置标签
        self.logger.debug(f"Set label by {threshold}.")

        # 检查阈值长度是否为1，如果不是则抛出异常
        if len(threshold) != 1:
            raise ValueError("Threshold length should be 1.")

        # 设置标签字段的属性：字段类型为浮点数，来源为交互数据，长度为1
        self.set_field_property(
            self.label_field, FeatureType.FLOAT, FeatureSource.INTERACTION, 1
        )
        
        # 遍历阈值字典中的字段和值
        for field, value in threshold.items():
            # 检查字段是否在交互特征中
            if field in self.inter_feat:
                # 根据字段值是否大于等于阈值生成0/1标签
                self.inter_feat[self.label_field] = (
                    self.inter_feat[field] >= value
                ).astype(int)
            else:
                # 如果字段不在交互特征中，抛出异常
                raise ValueError(f"Field [{field}] not in inter_feat.")
            
            # 如果字段不是标签字段，则删除该字段
            if field != self.label_field:
                self._del_col(self.inter_feat, field)

    def _get_remap_list(self, field_list):
        """Transfer set of fields in the same remapping space into remap list.

        If ``uid_field`` or ``iid_field`` in ``field_set``,
        field in :attr:`inter_feat` will be remapped firstly,
        then field in :attr:`user_feat` or :attr:`item_feat` will be remapped next, finally others.

        Args:
            field_list (numpy.ndarray): List of fields in the same remapping space.

        Returns:
            list:
            - feat (pandas.DataFrame)
            - field (str)
            - ftype (FeatureType)

            They will be concatenated in order, and remapped together.
        """

        remap_list = []
        for field in field_list:
            ftype = self.field2type[field]
            for feat in self.field2feats(field):
                remap_list.append((feat, field, ftype))
        return remap_list

    def _remap_ID_all(self):
        """Remap all token-like fields."""
        for alias in self.alias.values():
            remap_list = self._get_remap_list(alias)
            self._remap(remap_list)

        for field in self._rest_fields:
            remap_list = self._get_remap_list(np.array([field]))
            self._remap(remap_list)

    def _concat_remaped_tokens(self, remap_list):
        """Given ``remap_list``, concatenate values in order.

        Args:
            remap_list (list): See :meth:`_get_remap_list` for detail.

        Returns:
            tuple: tuple of:
            - tokens after concatenation.
            - split points that can be used to restore the concatenated tokens.
        """
        tokens = []
        for feat, field, ftype in remap_list:
            if ftype == FeatureType.TOKEN:
                tokens.append(feat[field].values)
            elif ftype == FeatureType.TOKEN_SEQ:
                tokens.append(feat[field].agg(np.concatenate))
        split_point = np.cumsum(list(map(len, tokens)))[:-1]
        tokens = np.concatenate(tokens)
        return tokens, split_point

    def _remap(self, remap_list):
        """Remap tokens using :meth:`pandas.factorize`.

        Args:
            remap_list (list): See :meth:`_get_remap_list` for detail.
        """
        # 如果remap_list为空，则直接返回，不进行任何操作
        if len(remap_list) == 0:
            return
        
        # 调用_concat_remaped_tokens方法，将remap_list中的tokens合并，并返回合并后的tokens和分割点
        tokens, split_point = self._concat_remaped_tokens(remap_list)
        
        # 使用pandas的factorize方法对tokens进行重新编码，返回新的id列表和唯一的tokens
        new_ids_list, mp = pd.factorize(tokens)
        
        # 将new_ids_list加上1（为了避开0，通常0用于填充标记），然后按照split_point进行分割
        new_ids_list = np.split(new_ids_list + 1, split_point)
        
        # 将唯一的tokens前面加上[PAD]标记，形成一个包含所有tokens的数组
        mp = np.array(["[PAD]"] + list(mp))
        
        # 创建一个字典，将每个token映射到其对应的id
        token_id = {t: i for i, t in enumerate(mp)}

        # 遍历remap_list中的每个元素，更新field2id_token和field2token_id，并根据ftype更新feat中的field
        for (feat, field, ftype), new_ids in zip(remap_list, new_ids_list):
            # 如果field还没有在field2id_token中，则将其添加到field2id_token和field2token_id中
            if field not in self.field2id_token:
                self.field2id_token[field] = mp
                self.field2token_id[field] = token_id
            # 如果ftype是TOKEN类型，则直接将new_ids赋值给feat[field]
            if ftype == FeatureType.TOKEN:
                feat[field] = new_ids
            # 如果ftype是TOKEN_SEQ类型，则根据feat[field]的长度进行分割，并将分割后的new_ids赋值给feat[field]
            elif ftype == FeatureType.TOKEN_SEQ:
                split_point = np.cumsum(feat[field].agg(len))[:-1]
                feat[field] = np.split(new_ids, split_point)

    def _change_feat_format(self):
        """Change feat format from :class:`pandas.DataFrame` to :class:`Interaction`."""
        for feat_name in self.feat_name_list:
            feat = getattr(self, feat_name)
            setattr(self, feat_name, self._dataframe_to_interaction(feat))

    def num(self, field):
        """给定字段`field`，对于token-like类型的字段，返回重新映射后的不同token的数量；
        对于float-like类型的字段，返回`1`。

        Args:
            field (str): 要获取token数量的字段名称。

        Returns:
            int: 不同token的数量（如果`field`是float-like类型的字段，则返回`1`）。
        """
        # 检查字段是否在field2type字典中，如果不在则抛出错误
        if field not in self.field2type:
            raise ValueError(f"Field [{field}] not defined in dataset.")

        # 如果字段类型是FLOAT或FLOAT_SEQ，并且该字段在配置文件的numerical_features列表中，
        # 则返回field2bucketnum中对应字段的值
        if (
            self.field2type[field] in {FeatureType.FLOAT, FeatureType.FLOAT_SEQ}
            and field in self.config["numerical_features"]
        ):
            return self.field2bucketnum[field]
        # 如果字段类型不是TOKEN或TOKEN_SEQ，则返回field2seqlen中对应字段的值
        elif self.field2type[field] not in {FeatureType.TOKEN, FeatureType.TOKEN_SEQ}:
            return self.field2seqlen[field]
        # 否则，返回field2id_token中对应字段的token数量
        else:
            return len(self.field2id_token[field])

    def fields(self, ftype=None, source=None):
        """Given type and source of features, return all the field name of this type and source.
        If ``ftype == None``, the type of returned fields is not restricted.
        If ``source == None``, the source of returned fields is not restricted.

        Args:
            ftype (FeatureType, optional): Type of features. Defaults to ``None``.
            source (FeatureSource, optional): Source of features. Defaults to ``None``.

        Returns:
            list: List of field names.
        """
        ftype = set(ftype) if ftype is not None else set(FeatureType)
        source = set(source) if source is not None else set(FeatureSource)
        ret = []
        for field in self.field2type:
            tp = self.field2type[field]
            src = self.field2source[field]
            if tp in ftype and src in source:
                ret.append(field)
        return ret

    @property
    def float_like_fields(self):
        """Get fields of type :obj:`~recbole.utils.enum_type.FeatureType.FLOAT` and
        :obj:`~recbole.utils.enum_type.FeatureType.FLOAT_SEQ`.

        Returns:
            list: List of field names.
        """
        return self.fields(ftype=[FeatureType.FLOAT, FeatureType.FLOAT_SEQ])

    @property
    def token_like_fields(self):
        """Get fields of type :obj:`~recbole.utils.enum_type.FeatureType.TOKEN` and
        :obj:`~recbole.utils.enum_type.FeatureType.TOKEN_SEQ`.

        Returns:
            list: List of field names.
        """
        return self.fields(ftype=[FeatureType.TOKEN, FeatureType.TOKEN_SEQ])

    @property
    def seq_fields(self):
        """Get fields of type :obj:`~recbole.utils.enum_type.FeatureType.TOKEN_SEQ` and
        :obj:`~recbole.utils.enum_type.FeatureType.FLOAT_SEQ`.

        Returns:
            list: List of field names.
        """
        return self.fields(ftype=[FeatureType.FLOAT_SEQ, FeatureType.TOKEN_SEQ])

    @property
    def non_seq_fields(self):
        """Get fields of type :obj:`~recbole.utils.enum_type.FeatureType.TOKEN` and
        :obj:`~recbole.utils.enum_type.FeatureType.FLOAT`.

        Returns:
            list: List of field names.
        """
        return self.fields(ftype=[FeatureType.FLOAT, FeatureType.TOKEN])

    def set_field_property(self, field, field_type, field_source, field_seqlen):
        """设置新字段的属性。

        该函数用于为新字段设置属性信息，包括字段的类型、来源以及序列的最大长度。

        Args:
            field (str): 新字段的名称。
            field_type (FeatureType): 新字段的类型。
            field_source (FeatureSource): 新字段的来源。
            field_seqlen (int): ``field`` 字段中序列的最大长度。
                如果 ``field`` 的类型不是序列类型，则该值为 ``1``。
        """
        # 将字段名称映射到其类型，存储在 self.field2type 字典中
        self.field2type[field] = field_type
        # 将字段名称映射到其来源，存储在 self.field2source 字典中
        self.field2source[field] = field_source
        # 将字段名称映射到其序列最大长度，存储在 self.field2seqlen 字典中
        self.field2seqlen[field] = field_seqlen

    def copy_field_property(self, dest_field, source_field):
        """Copy properties from ``dest_field`` towards ``source_field``.

        Args:
            dest_field (str): Destination field.
            source_field (str): Source field.
        """
        self.field2type[dest_field] = self.field2type[source_field]
        self.field2source[dest_field] = self.field2source[source_field]
        self.field2seqlen[dest_field] = self.field2seqlen[source_field]

    def field2feats(self, field):
        """
        根据给定的字段名，返回与该字段相关的特征数据。

        参数:
        - field (str): 字段名，表示需要获取特征的字段。

        返回:
        - feats (list): 与字段相关的特征数据列表。
        """
        # 检查字段是否在field2source字典中定义，如果未定义，抛出错误
        if field not in self.field2source:
            raise ValueError(f"Field [{field}] not defined in dataset.")
        
        # 如果字段是用户ID字段
        if field == self.uid_field:
            # 初始化特征列表，包含交互特征数据
            feats = [self.inter_feat]
            # 如果用户特征数据存在，将其加入特征列表
            if self.user_feat is not None:
                feats.append(self.user_feat)
        
        # 如果字段是物品ID字段
        elif field == self.iid_field:
            # 初始化特征列表，包含交互特征数据
            feats = [self.inter_feat]
            # 如果物品特征数据存在，将其加入特征列表
            if self.item_feat is not None:
                feats.append(self.item_feat)
        
        # 如果字段既不是用户ID字段，也不是物品ID字段
        else:
            # 获取字段的来源
            source = self.field2source[field]
            # 如果来源不是字符串类型（可能是枚举类型），将其转换为字符串
            if not isinstance(source, str):
                source = source.value
            # 根据来源获取相应的特征数据
            feats = [getattr(self, f"{source}_feat")]
        
        # 返回特征数据列表
        return feats

    def token2id(self, field, tokens):
        """Map external tokens to internal ids.

        Args:
            field (str): Field of external tokens.
            tokens (str, list or numpy.ndarray): External tokens.

        Returns:
            int or numpy.ndarray: The internal ids of external tokens.
        """
        if isinstance(tokens, str):
            if tokens in self.field2token_id[field]:
                return self.field2token_id[field][tokens]
            else:
                raise ValueError(f"token [{tokens}] is not existed in {field}")
        elif isinstance(tokens, (list, np.ndarray)):
            return np.array([self.token2id(field, token) for token in tokens])
        else:
            raise TypeError(f"The type of tokens [{tokens}] is not supported")

    def id2token(self, field, ids):
        """Map internal ids to external tokens.

        Args:
            field (str): Field of internal ids.
            ids (int, list, numpy.ndarray or torch.Tensor): Internal ids.

        Returns:
            str or numpy.ndarray: The external tokens of internal ids.
        """
        try:
            return self.field2id_token[field][ids]
        except IndexError:
            if isinstance(ids, list):
                raise ValueError(f"[{ids}] is not a one-dimensional list.")
            else:
                raise ValueError(f"[{ids}] is not a valid ids.")

    def counter(self, field):
        """Given ``field``, if it is a token field in ``inter_feat``,
        return the counter containing the occurrences times in ``inter_feat`` of different tokens,
        for other cases, raise ValueError.

        Args:
            field (str): field name to get token counter.

        Returns:
            Counter: The counter of different tokens.
        """
        if field not in self.inter_feat:
            raise ValueError(f"Field [{field}] is not defined in ``inter_feat``.")
        if self.field2type[field] == FeatureType.TOKEN:
            if isinstance(self.inter_feat, pd.DataFrame):
                return Counter(self.inter_feat[field].values)
            else:
                return Counter(self.inter_feat[field].numpy())
        else:
            raise ValueError(f"Field [{field}] is not a token field.")

    @property
    def user_counter(self):
        """Get the counter containing the occurrences times in ``inter_feat`` of different users.

        Returns:
            Counter: The counter of different users.
        """
        self._check_field("uid_field")
        return self.counter(self.uid_field)

    @property
    def item_counter(self):
        """Get the counter containing the occurrences times in ``inter_feat`` of different items.

        Returns:
            Counter: The counter of different items.
        """
        self._check_field("iid_field")
        return self.counter(self.iid_field)

    @property
    def user_num(self):
        """Get the number of different tokens of ``self.uid_field``.

        Returns:
            int: Number of different tokens of ``self.uid_field``.
        """
        self._check_field("uid_field")
        return self.num(self.uid_field)

    @property
    def item_num(self):
        """Get the number of different tokens of ``self.iid_field``.

        Returns:
            int: Number of different tokens of ``self.iid_field``.
        """
        self._check_field("iid_field")
        return self.num(self.iid_field)

    @property
    def inter_num(self):
        """Get the number of interaction records.

        Returns:
            int: Number of interaction records.
        """
        return len(self.inter_feat)

    @property
    def avg_actions_of_users(self):
        """Get the average number of users' interaction records.

        Returns:
            numpy.float64: Average number of users' interaction records.
        """
        if isinstance(self.inter_feat, pd.DataFrame):
            return np.mean(self.inter_feat.groupby(self.uid_field).size())
        else:
            return np.mean(
                list(Counter(self.inter_feat[self.uid_field].numpy()).values())
            )

    @property
    def avg_actions_of_items(self):
        """Get the average number of items' interaction records.

        Returns:
            numpy.float64: Average number of items' interaction records.
        """
        if isinstance(self.inter_feat, pd.DataFrame):
            return np.mean(self.inter_feat.groupby(self.iid_field).size())
        else:
            return np.mean(
                list(Counter(self.inter_feat[self.iid_field].numpy()).values())
            )

    @property
    def sparsity(self):
        """Get the sparsity of this dataset.

        Returns:
            float: Sparsity of this dataset.
        """
        return 1 - self.inter_num / self.user_num / self.item_num

    def _check_field(self, *field_names):
        """Given a name of attribute, check if it's exist.

        Args:
            *field_names (str): Fields to be checked.
        """
        for field_name in field_names:
            if getattr(self, field_name, None) is None:
                raise ValueError(f"{field_name} isn't set.")

    def join(self, df):
        """Given interaction feature, join user/item feature into it.

        Args:
            df (Interaction): Interaction feature to be joint.

        Returns:
            Interaction: Interaction feature after joining operation.
        """
        if self.user_feat is not None and self.uid_field in df:
            df.update(self.user_feat[df[self.uid_field]])
        if self.item_feat is not None and self.iid_field in df:
            df.update(self.item_feat[df[self.iid_field]])
        return df

    def __getitem__(self, index, join=True):
        df = self.inter_feat[index]
        return self.join(df) if join else df

    def __len__(self):
        return len(self.inter_feat)

    def __repr__(self):
        return self.__str__()

    def __str__(self):
        info = [set_color(self.dataset_name, "pink")]
        if self.uid_field:
            info.extend(
                [
                    set_color("The number of users", "blue") + f": {self.user_num}",
                    set_color("Average actions of users", "blue")
                    + f": {self.avg_actions_of_users}",
                ]
            )
        if self.iid_field:
            info.extend(
                [
                    set_color("The number of items", "blue") + f": {self.item_num}",
                    set_color("Average actions of items", "blue")
                    + f": {self.avg_actions_of_items}",
                ]
            )
        info.append(set_color("The number of inters", "blue") + f": {self.inter_num}")
        if self.uid_field and self.iid_field:
            info.append(
                set_color("The sparsity of the dataset", "blue")
                + f": {self.sparsity * 100}%"
            )
        info.append(set_color("Remain Fields", "blue") + f": {list(self.field2type)}")
        return "\n".join(info)

    def copy(self, new_inter_feat):
        """Given a new interaction feature, return a new :class:`Dataset` object,
        whose interaction feature is updated with ``new_inter_feat``, and all the other attributes the same.

        Args:
            new_inter_feat (Interaction): The new interaction feature need to be updated.

        Returns:
            :class:`~Dataset`: the new :class:`~Dataset` object, whose interaction feature has been updated.
        """
        nxt = copy.copy(self)
        nxt.inter_feat = new_inter_feat
        return nxt

    def _drop_unused_col(self):
        """Drop columns which are loaded for data preparation but not used in model."""
        unused_col = self.config["unused_col"]
        if unused_col is None:
            return

        for feat_name, unused_fields in unused_col.items():
            feat = getattr(self, feat_name + "_feat")
            for field in unused_fields:
                if field not in feat:
                    self.logger.warning(
                        f"Field [{field}] is not in [{feat_name}_feat], which can not be set in `unused_col`."
                    )
                    continue
                self._del_col(feat, field)

    def _grouped_index(self, group_by_list):
        index = {}
        for i, key in enumerate(group_by_list):
            if key not in index:
                index[key] = [i]
            else:
                index[key].append(i)
        return index.values()

    def _calcu_split_ids(self, tot, ratios):
        """Given split ratios, and total number, calculate the number of each part after splitting.

        Other than the first one, each part is rounded down.

        Args:
            tot (int): Total number.
            ratios (list): List of split ratios. No need to be normalized.

        Returns:
            list: Number of each part after splitting.
        """
        cnt = [int(ratios[i] * tot) for i in range(len(ratios))]
        cnt[0] = tot - sum(cnt[1:])
        for i in range(1, len(ratios)):
            if cnt[0] <= 1:
                break
            if 0 < ratios[-i] * tot < 1:
                cnt[-i] += 1
                cnt[0] -= 1
        split_ids = np.cumsum(cnt)[:-1]
        return list(split_ids)

    def split_by_ratio(self, ratios, group_by=None):
        """Split interaction records by ratios.

        Args:
            ratios (list): List of split ratios. No need to be normalized.
            group_by (str, optional): Field name that interaction records should grouped by before splitting.
                Defaults to ``None``

        Returns:
            list: List of :class:`~Dataset`, whose interaction features has been split.

        Note:
            Other than the first one, each part is rounded down.
        """
        self.logger.debug(f"split by ratios [{ratios}], group_by=[{group_by}]")
        tot_ratio = sum(ratios)
        ratios = [_ / tot_ratio for _ in ratios]

        if group_by is None:
            tot_cnt = self.__len__()
            split_ids = self._calcu_split_ids(tot=tot_cnt, ratios=ratios)
            next_index = [
                range(start, end)
                for start, end in zip([0] + split_ids, split_ids + [tot_cnt])
            ]
        else:
            grouped_inter_feat_index = self._grouped_index(
                self.inter_feat[group_by].numpy()
            )
            next_index = [[] for _ in range(len(ratios))]
            for grouped_index in grouped_inter_feat_index:
                tot_cnt = len(grouped_index)
                split_ids = self._calcu_split_ids(tot=tot_cnt, ratios=ratios)
                for index, start, end in zip(
                    next_index, [0] + split_ids, split_ids + [tot_cnt]
                ):
                    index.extend(grouped_index[start:end])

        self._drop_unused_col()
        next_df = [self.inter_feat[index] for index in next_index]
        next_ds = [self.copy(_) for _ in next_df]
        return next_ds

    def _split_index_by_leave_one_out(self, grouped_index, leave_one_num):
        """Split indexes by strategy leave one out.

        Args:
            grouped_index (list of list of int): Index to be split.
            leave_one_num (int): Number of parts whose length is expected to be ``1``.

        Returns:
            list: List of index that has been split.
        """
        next_index = [[] for _ in range(leave_one_num + 1)]
        for index in grouped_index:
            index = list(index)
            tot_cnt = len(index)
            legal_leave_one_num = min(leave_one_num, tot_cnt - 1)
            pr = tot_cnt - legal_leave_one_num
            next_index[0].extend(index[:pr])
            for i in range(legal_leave_one_num):
                next_index[-legal_leave_one_num + i].append(index[pr])
                pr += 1
        return next_index

    def leave_one_out(self, group_by, leave_one_mode):
        """Split interaction records by leave one out strategy.

        Args:
            group_by (str): Field name that interaction records should grouped by before splitting.
            leave_one_mode (str): The way to leave one out. It can only take three values:
                'valid_and_test', 'valid_only' and 'test_only'.

        Returns:
            list: List of :class:`~Dataset`, whose interaction features has been split.
        """
        self.logger.debug(
            f"leave one out, group_by=[{group_by}], leave_one_mode=[{leave_one_mode}]"
        )
        if group_by is None:
            raise ValueError("leave one out strategy require a group field")

        grouped_inter_feat_index = self._grouped_index(
            self.inter_feat[group_by].numpy()
        )
        if leave_one_mode == "valid_and_test":
            next_index = self._split_index_by_leave_one_out(
                grouped_inter_feat_index, leave_one_num=2
            )
        elif leave_one_mode == "valid_only":
            next_index = self._split_index_by_leave_one_out(
                grouped_inter_feat_index, leave_one_num=1
            )
            next_index.append([])
        elif leave_one_mode == "test_only":
            next_index = self._split_index_by_leave_one_out(
                grouped_inter_feat_index, leave_one_num=1
            )
            next_index = [next_index[0], [], next_index[1]]
        else:
            raise NotImplementedError(
                f"The leave_one_mode [{leave_one_mode}] has not been implemented."
            )

        self._drop_unused_col()
        next_df = [self.inter_feat[index] for index in next_index]
        next_ds = [self.copy(_) for _ in next_df]
        return next_ds

    def shuffle(self):
        """Shuffle the interaction records inplace."""
        self.inter_feat.shuffle()

    def sort(self, by, ascending=True):
        """Sort the interaction records inplace.

        Args:
            by (str or list of str): Field that as the key in the sorting process.
            ascending (bool or list of bool, optional): Results are ascending if ``True``, otherwise descending.
                Defaults to ``True``
        """
        self.inter_feat.sort(by=by, ascending=ascending)

    def build(self):
        """Processing dataset according to evaluation setting, including Group, Order and Split.
        根据评估设置处理数据集，包括分组、排序和分割。
        详细信息请参见 :class:`~recbole.config.eval_setting.EvalSetting`。

        Returns:
            list: List of built :class:`Dataset`.
            返回一个包含构建好的 :class:`Dataset` 对象的列表。
        """
        # 更改特征格式
        self._change_feat_format()

        # 如果benchmark文件名列表不为空，则进行处理
        if self.benchmark_filename_list is not None:
            # 删除未使用的列
            self._drop_unused_col()
            # 计算文件大小的累积和
            cumsum = list(np.cumsum(self.file_size_list))
            # 根据累积和将交互特征分割成多个数据集
            datasets = [
                self.copy(self.inter_feat[start:end])
                for start, end in zip([0] + cumsum[:-1], cumsum)
            ]
            return datasets

        # 排序处理
        ordering_args = self.config["eval_args"]["order"]
        if ordering_args == "RO":
            # 随机打乱数据集
            self.shuffle()
        elif ordering_args == "TO":
            # 按照时间字段排序
            self.sort(by=self.time_field)
        else:
            # 如果排序方法未实现，抛出异常
            raise NotImplementedError(
                f"The ordering_method [{ordering_args}] has not been implemented."
            )

        # 分割和分组处理
        split_args = self.config["eval_args"]["split"]
        if split_args is None:
            # 如果分割参数为空，抛出异常
            raise ValueError("The split_args in eval_args should not be None.")
        if not isinstance(split_args, dict):
            # 如果分割参数不是字典，抛出异常
            raise ValueError(f"The split_args [{split_args}] should be a dict.")

        # 获取分割模式
        split_mode = list(split_args.keys())[0]
        assert len(split_args.keys()) == 1
        # 获取分组依据
        group_by = self.config["eval_args"]["group_by"]
        if split_mode == "RS":
            # 如果分割模式是比例分割
            if not isinstance(split_args["RS"], list):
                # 如果RS参数不是列表，抛出异常
                raise ValueError(f'The value of "RS" [{split_args}] should be a list.')
            if group_by is None or group_by.lower() == "none":
                # 如果分组依据为空，按比例分割数据集
                datasets = self.split_by_ratio(split_args["RS"], group_by=None)
            elif group_by == "user":
                # 如果分组依据是用户，按用户和比例分割数据集
                datasets = self.split_by_ratio(
                    split_args["RS"], group_by=self.uid_field
                )
            else:
                # 如果分组方法未实现，抛出异常
                raise NotImplementedError(
                    f"The grouping method [{group_by}] has not been implemented."
                )
        elif split_mode == "LS":
            # 如果分割模式是留一法
            datasets = self.leave_one_out(
                group_by=self.uid_field, leave_one_mode=split_args["LS"]
            )
        else:
            # 如果分割方法未实现，抛出异常
            raise NotImplementedError(
                f"The splitting_method [{split_mode}] has not been implemented."
            )

        # 返回处理后的数据集列表
        return datasets

    def save(self):
        """Saving this :class:`Dataset` object to :attr:`config['checkpoint_dir']`."""
        save_dir = self.config["checkpoint_dir"]
        ensure_dir(save_dir)
        file = os.path.join(
            save_dir, f'{self.config["dataset"]}-{self.__class__.__name__}.pth'
        )
        self.logger.info(
            set_color("Saving filtered dataset into ", "pink") + f"[{file}]"
        )
        with open(file, "wb") as f:
            pickle.dump(self, f)

    def get_user_feature(self):
        """
        Returns:
            Interaction: user features
        """
        if self.user_feat is None:
            self._check_field("uid_field")
            return Interaction({self.uid_field: torch.arange(self.user_num)})
        else:
            return self.user_feat

    def get_item_feature(self):
        """
        Returns:
            Interaction: item features
        """
        if self.item_feat is None:
            self._check_field("iid_field")
            return Interaction({self.iid_field: torch.arange(self.item_num)})
        else:
            return self.item_feat

    def _create_sparse_matrix(
        self, df_feat, source_field, target_field, form="coo", value_field=None
    ):
        """Get sparse matrix that describe relations between two fields.

        Source and target should be token-like fields.

        Sparse matrix has shape (``self.num(source_field)``, ``self.num(target_field)``).

        For a row of <src, tgt>, ``matrix[src, tgt] = 1`` if ``value_field`` is ``None``,
        else ``matrix[src, tgt] = df_feat[value_field][src, tgt]``.

        Args:
            df_feat (Interaction): Feature where src and tgt exist.
            source_field (str): Source field
            target_field (str): Target field
            form (str, optional): Sparse matrix format. Defaults to ``coo``.
            value_field (str, optional): Data of sparse matrix, which should exist in ``df_feat``.
                Defaults to ``None``.

        Returns:
            scipy.sparse: Sparse matrix in form ``coo`` or ``csr``.
        """
        src = df_feat[source_field]
        tgt = df_feat[target_field]
        if value_field is None:
            data = np.ones(len(df_feat))
        else:
            if value_field not in df_feat:
                raise ValueError(
                    f"Value_field [{value_field}] should be one of `df_feat`'s features."
                )
            data = df_feat[value_field]

        mat = coo_matrix(
            (data, (src, tgt)), shape=(self.num(source_field), self.num(target_field))
        )

        if form == "coo":
            return mat
        elif form == "csr":
            return mat.tocsr()
        else:
            raise NotImplementedError(
                f"Sparse matrix format [{form}] has not been implemented."
            )

    def _create_graph(
        self, tensor_feat, source_field, target_field, form="dgl", value_field=None
    ):
        """Get graph that describe relations between two fields.

        Source and target should be token-like fields.

        For an edge of <src, tgt>, ``graph[src, tgt] = 1`` if ``value_field`` is ``None``,
        else ``graph[src, tgt] = df_feat[value_field][src, tgt]``.

        Currently, we support graph in `DGL`_ and `PyG`_.

        Args:
            tensor_feat (Interaction): Feature where src and tgt exist.
            source_field (str): Source field
            target_field (str): Target field
            form (str, optional): Library of graph data structure. Defaults to ``dgl``.
            value_field (str, optional): edge attributes of graph, which should exist in ``df_feat``.
                Defaults to ``None``.

        Returns:
            Graph of relations.

        .. _DGL:
            https://www.dgl.ai/

        .. _PyG:
            https://github.com/rusty1s/pytorch_geometric
        """
        src = tensor_feat[source_field]
        tgt = tensor_feat[target_field]

        if form == "dgl":
            import dgl

            graph = dgl.graph((src, tgt))
            if value_field is not None:
                if isinstance(value_field, str):
                    value_field = {value_field}
                for k in value_field:
                    graph.edata[k] = tensor_feat[k]
            return graph
        elif form == "pyg":
            from torch_geometric.data import Data

            edge_attr = tensor_feat[value_field] if value_field else None
            graph = Data(edge_index=torch.stack([src, tgt]), edge_attr=edge_attr)
            return graph
        else:
            raise NotImplementedError(
                f"Graph format [{form}] has not been implemented."
            )

    def inter_matrix(self, form="coo", value_field=None):
        """Get sparse matrix that describe interactions between user_id and item_id.

        Sparse matrix has shape (user_num, item_num).

        For a row of <src, tgt>, ``matrix[src, tgt] = 1`` if ``value_field`` is ``None``,
        else ``matrix[src, tgt] = self.inter_feat[src, tgt]``.

        Args:
            form (str, optional): Sparse matrix format. Defaults to ``coo``.
            value_field (str, optional): Data of sparse matrix, which should exist in ``df_feat``.
                Defaults to ``None``.

        Returns:
            scipy.sparse: Sparse matrix in form ``coo`` or ``csr``.
        """
        if not self.uid_field or not self.iid_field:
            raise ValueError(
                "dataset does not exist uid/iid, thus can not converted to sparse matrix."
            )
        return self._create_sparse_matrix(
            self.inter_feat, self.uid_field, self.iid_field, form, value_field
        )

    def _history_matrix(self, row, value_field=None, max_history_len=None):
        """Get dense matrix describe user/item's history interaction records.

        ``history_matrix[i]`` represents ``i``'s history interacted item_id.

        ``history_value[i]`` represents ``i``'s history interaction records' values.
            ``0`` if ``value_field = None``.

        ``history_len[i]`` represents number of ``i``'s history interaction records.

        ``0`` is used as padding.

        Args:
            row (str): ``user`` or ``item``.
            value_field (str, optional): Data of matrix, which should exist in ``self.inter_feat``.
                Defaults to ``None``.
            max_history_len (int): The maximum number of history interaction records.
                Defaults to ``None``.

        Returns:
            tuple:
                - History matrix (torch.Tensor): ``history_matrix`` described above.
                - History values matrix (torch.Tensor): ``history_value`` described above.
                - History length matrix (torch.Tensor): ``history_len`` described above.
        """
        self._check_field("uid_field", "iid_field")

        inter_feat = copy.deepcopy(self.inter_feat)
        inter_feat.shuffle()
        user_ids, item_ids = (
            inter_feat[self.uid_field].numpy(),
            inter_feat[self.iid_field].numpy(),
        )
        if value_field is None:
            values = np.ones(len(inter_feat))
        else:
            if value_field not in inter_feat:
                raise ValueError(
                    f"Value_field [{value_field}] should be one of `inter_feat`'s features."
                )
            values = inter_feat[value_field].numpy()

        if row == "user":
            row_num, max_col_num = self.user_num, self.item_num
            row_ids, col_ids = user_ids, item_ids
        else:
            row_num, max_col_num = self.item_num, self.user_num
            row_ids, col_ids = item_ids, user_ids

        history_len = np.zeros(row_num, dtype=np.int64)
        for row_id in row_ids:
            history_len[row_id] += 1

        max_inter_num = np.max(history_len)
        if max_history_len is not None:
            col_num = min(max_history_len, max_inter_num)
        else:
            col_num = max_inter_num

        if col_num > max_col_num * 0.2:
            self.logger.warning(
                f"Max value of {row}'s history interaction records has reached "
                f"{col_num / max_col_num * 100}% of the total."
            )

        history_matrix = np.zeros((row_num, col_num), dtype=np.int64)
        history_value = np.zeros((row_num, col_num))
        history_len[:] = 0
        for row_id, value, col_id in zip(row_ids, values, col_ids):
            if history_len[row_id] >= col_num:
                continue
            history_matrix[row_id, history_len[row_id]] = col_id
            history_value[row_id, history_len[row_id]] = value
            history_len[row_id] += 1

        return (
            torch.LongTensor(history_matrix),
            torch.FloatTensor(history_value),
            torch.LongTensor(history_len),
        )

    def history_item_matrix(self, value_field=None, max_history_len=None):
        """Get dense matrix describe user's history interaction records.

        ``history_matrix[i]`` represents user ``i``'s history interacted item_id.

        ``history_value[i]`` represents user ``i``'s history interaction records' values,
        ``0`` if ``value_field = None``.

        ``history_len[i]`` represents number of user ``i``'s history interaction records.

        ``0`` is used as padding.

        Args:
            value_field (str, optional): Data of matrix, which should exist in ``self.inter_feat``.
                Defaults to ``None``.

            max_history_len (int): The maximum number of user's history interaction records.
                Defaults to ``None``.

        Returns:
            tuple:
                - History matrix (torch.Tensor): ``history_matrix`` described above.
                - History values matrix (torch.Tensor): ``history_value`` described above.
                - History length matrix (torch.Tensor): ``history_len`` described above.
        """
        return self._history_matrix(
            row="user", value_field=value_field, max_history_len=max_history_len
        )

    def history_user_matrix(self, value_field=None, max_history_len=None):
        """Get dense matrix describe item's history interaction records.

        ``history_matrix[i]`` represents item ``i``'s history interacted item_id.

        ``history_value[i]`` represents item ``i``'s history interaction records' values,
        ``0`` if ``value_field = None``.

        ``history_len[i]`` represents number of item ``i``'s history interaction records.

        ``0`` is used as padding.

        Args:
            value_field (str, optional): Data of matrix, which should exist in ``self.inter_feat``.
                Defaults to ``None``.

            max_history_len (int): The maximum number of item's history interaction records.
                Defaults to ``None``.

        Returns:
            tuple:
                - History matrix (torch.Tensor): ``history_matrix`` described above.
                - History values matrix (torch.Tensor): ``history_value`` described above.
                - History length matrix (torch.Tensor): ``history_len`` described above.
        """
        return self._history_matrix(
            row="item", value_field=value_field, max_history_len=max_history_len
        )

    def get_preload_weight(self, field):
        """Get preloaded weight matrix, whose rows are sorted by token ids.

        ``0`` is used as padding.

        Args:
            field (str): preloaded feature field name.

        Returns:
            numpy.ndarray: preloaded weight matrix. See :doc:`../user_guide/config/data_settings` for details.
        """
        if field not in self._preloaded_weight:
            raise ValueError(f"Field [{field}] not in preload_weight")
        return self._preloaded_weight[field]

    def _dataframe_to_interaction(self, data):
        """Convert :class:`pandas.DataFrame` to :class:`~recbole.data.interaction.Interaction`.

        Args:
            data (pandas.DataFrame): data to be converted.

        Returns:
            :class:`~recbole.data.interaction.Interaction`: Converted data.
        """
        new_data = {}
        for k in data:
            value = data[k].values
            ftype = self.field2type[k]
            if ftype == FeatureType.TOKEN:
                new_data[k] = torch.LongTensor(value)
            elif ftype == FeatureType.FLOAT:
                if k in self.config["numerical_features"]:
                    new_data[k] = torch.FloatTensor(value.tolist())
                else:
                    new_data[k] = torch.FloatTensor(value)
            elif ftype == FeatureType.TOKEN_SEQ:
                seq_data = [torch.LongTensor(d[: self.field2seqlen[k]]) for d in value]
                new_data[k] = rnn_utils.pad_sequence(seq_data, batch_first=True)
            elif ftype == FeatureType.FLOAT_SEQ:
                if k in self.config["numerical_features"]:
                    base = [
                        torch.FloatTensor(d[0][: self.field2seqlen[k]]) for d in value
                    ]
                    base = rnn_utils.pad_sequence(base, batch_first=True)
                    index = [
                        torch.FloatTensor(d[1][: self.field2seqlen[k]]) for d in value
                    ]
                    index = rnn_utils.pad_sequence(index, batch_first=True)
                    new_data[k] = torch.stack([base, index], dim=-1)
                else:
                    seq_data = [
                        torch.FloatTensor(d[: self.field2seqlen[k]]) for d in value
                    ]
                    new_data[k] = rnn_utils.pad_sequence(seq_data, batch_first=True)
        return Interaction(new_data)
