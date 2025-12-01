# NeuroBOLT: Resting-state EEG-to-fMRI Synthesis with Multi-dimensional Feature Mapping



原文链接：https://arxiv.org/pdf/2410.05341



github链接：https://github.com/soupeeli/NeuroBOLT



# 1. 项目简介

核磁共振成像技术(fMRI)是现代神经科学中不可或缺的工具，能够以毫秒级毫米级空间分辨率，非侵入性地观察全脑动态。然而，fMRI被高昂的运行成本和缺乏移动性等问题限制。随着跨模态合成和脑解码技术的迅速发展，深度神经网络已成为一种有前景的解决方案，可从更易获取且便携的脑电图（EEG）中直接推断全脑高分辨率的 fMRI 特征。然而，从神经活动到 fMRI 血氧水平依赖（BOLD）反应的复杂映射关系，以及 EEG 的空间模糊性，在建模和可解释性方面都带来了巨大挑战。目前研究中对 fMRI 信号的推断仍局限于少量脑区，并且仅限于单一状态（如静息态或特定任务）。预测其他脑区的 fMRI 信号，以及在不同条件之间泛化的能力，仍是该领域的重要空白。为应对这些挑战，我们提出了一个新颖且具备泛化能力的框架：NeuroBOLT（Neuro-to-BOLD Transformer），该方法通过整合时间、空间和频谱维度的多维表征学习，将原始 EEG 数据翻译为对应的全脑 fMRI 活动信号。我们的实验表明，NeuroBOLT 能够有效重建未见过的静息态 fMRI 信号，涵盖初级感觉区、高级认知区以及深部皮层下脑区，并在准确性上达到当前最先进水平，同时具备跨不同条件和不同采集场地推广的潜力，这显著推动了这两种神经影像模态的整合发展。



# 2. 面对挑战

1. fMRI存在时间分辨率低和血流动力学模糊的问题，这限制了其捕捉快速神经活动动态的精确时序能力。
2. 高成本、不可移动性一集金属植入物不兼容，进一步吸纳之了MRI在某些情境下的使用。
3. EEG在判断所测电信号的来源面临挑战。



# 3. 创新点

1. **具有泛化能力的EEG-to-fMRI翻译框架**

    提出了新的方法——NeuroBOLT，它利用多频谱表征从原始EEG数据中预测高维度fMRI信号，而无需依赖关于fMRI信号与EEG信号之间血流动力学延迟的预设假设。此外，模型可以适配任意数量的EEG通道，从而在不同实验条件下具有更高的通用性。

2. **对预测能力的全面评估**

    在被试特定和跨被试学习上进行了全面实验，覆盖初级感觉、高级认知和深部脑区等选定ROI。此外，还研究了该方法在静息态和任务态（听觉刺激）条件下采集的数据上的泛化能力。

3. **成功重建静息fMRI**

    这是首个成功利用原始 EEG 数据（仅使用相对较少的 26 个 EEG 电极）重建闭眼静息态 fMRI 信号的研究。



# 4. 整体框架流程图

**EEG-to-BOLD fMRI的整体流程图：**

![NeuroBOLT](./assets/overview.png)



**整体架构：**

![NeuroBOLT](./assets/overall_architecture.png)



## 4.1.损失函数的定义：

![loss](./assets/Loss.png)

    这是损失函数的定义，Yp,t=fΘ(Xt-T:t-1)代表输入的EEG数据御相应的fMRI预测结果之间的关系，Yp,t为真实的fMRI信号，L为衡量预测信号和真实信号之间的差异，文章里使用的是均方误差MSE。


## 4.2.LaBraM-Base模块

在上图的整体架构中，使用了LaBram模块并结合数据进行微调，得到脑电图信号的时空表征。并提出多尺度谱特征融合技术。获得更全面的谱特征表示。

代码model.py中


```python
    #用于提取EEG的时间和空间特征，输入x为闹电脑数据
    def forward_ts_features(self, x, input_chans=None, return_patch_tokens=False, return_all_tokens=False, **kwargs):
        batch_size, n, a, t = x.shape   #获取输入数据的批次、电极数、时间窗口和每个窗口的时间点数量
        input_time_window = a if t == self.patch_size else t    #计算有效窗口数，若t == self.patch_size，则用a当窗口数，否则用t当窗口数
        x = self.patch_embed(x) #将每个patch转换成嵌入向量

        cls_tokens = self.cls_token.expand(batch_size, -1, -1)  #创建cls标记并复制到整个批次

        x = torch.cat((cls_tokens, x), dim=1)   #将cls向量和嵌入向量拼在一起，cls向量在前嵌入向量在后   

        pos_embed_used = self.pos_embed[:, input_chans] if input_chans is not None else self.pos_embed  #给每个电极的片段分配空间位置信息
        if self.pos_embed is not None:  #若有空间向量嵌入，则将他加到片段向量中
            #调整空间向量尺寸，使它与时间向量匹配
            pos_embed = pos_embed_used[:, 1:, :].unsqueeze(2).expand(batch_size, -1, input_time_window, -1).flatten(1,
                                                                                                                    2)
            #将cls对应的空间嵌入和片段的空间嵌入向量拼在一起
            pos_embed = torch.cat((pos_embed_used[:, 0:1, :].expand(batch_size, -1, -1), pos_embed), dim=1)
            x = x + pos_embed   #将空间向量嵌入到片段向量

        if self.time_embed is not None: #若有时间向量嵌入，则将他加到片段向量中
            nc = n if t == self.patch_size else a   #确认电极数量
            time_embed = self.time_embed[:, 0:input_time_window, :].unsqueeze(1).expand(batch_size, nc, -1, -1).flatten(
                1, 2)   #调整时间嵌入的尺寸，让它和片段向量匹配
            x[:, 1:, :] += time_embed   #时间向量嵌入到片段向量

        x = self.pos_drop(x)    #加一层随机丢弃
        for blk in self.blocks: #将向量输入到transformer编码器
            x = blk(x, rel_pos_bias=None)

        x = self.norm(x)    #特征进行归一化
        if self.fc_norm is not None:    #若有全连接层归一化就按不同需求返回特征
            if return_all_tokens:   #返回所有特征
                return self.fc_norm(x)
            t = x[:, 1:, :]     #返回片段特征
            if return_patch_tokens: 
                return self.fc_norm(t)
            else:   #返回平均池化特征
                return self.fc_norm(t.mean(1))
        else:   #若无全连接归一化层，返回原始特征
            if return_all_tokens:
                return x
            elif return_patch_tokens:
                return x[:, 1:]
            else:
                return x[:, 0]

    def forward(self, x, input_chans=None, input_chans_spect=None, return_patch_tokens=False, return_all_tokens=False,
                **kwargs):
        '''
        x: [batch size, number of electrodes, number of patches, patch size]
        For example, for an EEG sample of 16 seconds with 64 electrodes, x will be [batch size, 64, 16, 200]
        '''
        #调用foward_ts_features，提取脑电空间时间特征
        x_tmp = self.forward_ts_features(x, input_chans=input_chans, return_patch_tokens=return_patch_tokens,
                                         return_all_tokens=return_all_tokens, **kwargs)
        x_mss = self.mss_module(rearrange(x, 'B N A T -> B N (A T)'), input_chans=input_chans_spect)    #调用LaBraM原生的多尺度光谱模块，提取脑电的光谱特征
        #输出分类结果或fMRI预测值
        x = self.head(self.head_act(x_mss + x_tmp)) # here adding activation function is optional, you can also directly add x_mss and x_tmp
      
        return x
```

对应的公式部分是

![NeuroBOLT](./assets/formula1.png)

最后片段向量eseg可以表示为由输出嵌入、时间嵌入和空间嵌入之和


## 4.3 多尺度光谱特征嵌入

代码model_multiscale.py中

```python
class PatchFrequencyEmbedding(nn.Module):   #定义频率嵌入向量
    def __init__(self, emb_size=256, n_freq=101):   #嵌入向量维度为256，输入频率点数量为101
        super().__init__()
        self.projection = nn.Linear(n_freq, emb_size)   #定义线性投影层，将101频率值输出为256维向量

    def forward(self, x):
        """
        x: (batch, freq, time)
        out: (batch, time, emb_size)
        """
        x = x.permute(0, 2, 1)  #输入维度为批次，频率和时间
        x = self.projection(x)  #返回嵌入向量（维度为批次，时间和嵌入）
        return x


class PatchWindowEmbedding(nn.Module):  #定义窗口嵌入向量
    def __init__(self, emb_size=20, n_freq=101):
        super().__init__()
        self.projection = nn.Linear(n_freq, emb_size)

    def forward(self, x):
        """
        x: (batch, ts, fre_emb)
        out: (batch, ts_emb, fre_emb)
        """
        x = x.permute(0, 2, 1)  #输入为批次、时间窗口数量和频率嵌入维度
        x = self.projection(x)  #线性投影
        x = x.permute(0, 2, 1)  #返回同一纬度后的批次-时间-频率嵌入维度
        return x
```

分别对应频率嵌入向量和窗口嵌入向量

![NeuroBOLT](./assets/formula2.png)

![NeuroBOLT](./assets/formula3.png)


```python
class ClassificationHead(nn.Sequential):
    def __init__(self, emb_size, n_classes):
        super().__init__()
        #定义头的内部层，按激活函数到线性投影顺序执行
        self.clshead = nn.Sequential(
            nn.ELU(),
            nn.Linear(emb_size, n_classes), #对应文中Linear(GELU(rst+rsp))
        )

    def forward(self, x):
        #将高位x传入分类头，得到类别logit
        out = self.clshead(x)
        return out
```


![NeuroBOLT](./assets/formula4.png)



# 5. 复现流程

## 数据集下载

在huggingface上下载EEG-fMRI数据集

```bash
powershell -ExecutionPolicy ByPass -c "irm https://hf.co/cli/install.ps1 | iex"
```

## 环境搭建

使用几行指令搭建环境
```bash
conda create -n neurobolt python=3.9

conda activate neurobolt

conda install pytorch==2.0.0 torchvision==0.15.0 torchaudio==2.0.0 pytorch-cuda=11.8 -c pytorch -c nvidia

conda install tensorboardX

pip install -r requirements.txt
```


## 实验的复现

由于实验配置要求过高，仅对丘脑Thalamus的EEG数据进行复现

复现结果如下

![NeuroBOLT](./assets/result_Thalamus.png)
