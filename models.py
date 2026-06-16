import torch
import torch.nn as nn
from transformers import BertPreTrainedModel, BertModel

class BertForSequenceClassificationWithResidual(BertPreTrainedModel):
    """BERT 分类模型，在分类器中加入残差连接和 BatchNorm"""
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.bert = BertModel(config)
        
        # 分类器：带残差和 BN 的 MLP
        hidden_size = config.hidden_size
        dropout = config.hidden_dropout_prob
        self.classifier = nn.Sequential(
            ResidualMLP(hidden_size, hidden_size, dropout),  # 第一层：残差块
            nn.Linear(hidden_size, hidden_size//2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size//2, config.num_labels)
        )
        
        self.init_weights()

    def forward(self, input_ids, attention_mask=None, token_type_ids=None,
                labels=None, **kwargs):
        outputs = self.bert(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            **kwargs
        )
        pooled_output = outputs[1]  # [CLS] 向量
        logits = self.classifier(pooled_output)
        
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
        return (loss, logits) if loss is not None else logits

class ResidualMLP(nn.Module):
    """带残差连接和 BatchNorm 的 MLP 块"""
    def __init__(self, in_dim, out_dim, dropout):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)
        # 残差投影：如果维度不匹配则用线性变换
        self.shortcut = nn.Identity() if in_dim == out_dim else nn.Linear(in_dim, out_dim)
    
    def forward(self, x):
        identity = self.shortcut(x)
        out = self.linear(x)
        out = self.bn(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = out + identity
        return out