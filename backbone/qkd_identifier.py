# --------------------------------------------------------------------------
# Identifier lượng tử của tác giả (CHÉP NGUYÊN VĂN từ backbone/vit_quan_adapter.py, dòng 15-441).
# Giữ nguyên để khớp Table 4 (6,188 tham số: Linear(768->2^q) + RY/RZ + bản EMA) và cơ chế anchor.
# Thêm ở cuối file: 2 hàm tiện ích (quantum_state, task_fidelity) để tính p_i có gradient cho L_QKD / L_s.
# --------------------------------------------------------------------------
import math
import torch
import torch.nn as nn

# ============ Quantum Circuit Components ============

class QuantumGate(nn.Module):
    """基础量子门"""
    def __init__(self, n_qubits: int):
        super().__init__()
        self.n_qubits = n_qubits
        self.dim = 2 ** n_qubits

class ParameterizedQuantumGate(QuantumGate):
    """参数化量子旋转门"""
    def __init__(self, n_qubits: int, qubit_idx: int, gate_type: str = 'RY'):
        super().__init__(n_qubits)
        self.qubit_idx = qubit_idx
        self.gate_type = gate_type
        self.theta = nn.Parameter(torch.randn(1) * 0.1)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        batch_size = state.size(0)
        device = state.device

        if self.gate_type == 'RY':
            cos_half = torch.cos(self.theta / 2)
            sin_half = torch.sin(self.theta / 2)
            gate_matrix = torch.tensor([
                [cos_half, -sin_half],
                [sin_half, cos_half]
            ], device=device, dtype=state.dtype)
        elif self.gate_type == 'RZ':
            exp_pos = torch.exp(1j * self.theta / 2)
            exp_neg = torch.exp(-1j * self.theta / 2)
            gate_matrix = torch.tensor([
                [exp_neg, 0],
                [0, exp_pos]
            ], device=device, dtype=state.dtype)
        else:
            raise ValueError(f"Unsupported gate type: {self.gate_type}")

        full_gate = self._construct_full_gate(gate_matrix, device, state.dtype)
        return torch.matmul(full_gate, state.unsqueeze(-1)).squeeze(-1)

    def _construct_full_gate(self, gate_matrix: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.n_qubits == 1:
            return gate_matrix
        ops = [torch.eye(2, device=device, dtype=dtype) for _ in range(self.n_qubits)]
        ops[self.qubit_idx] = gate_matrix
        result = ops[0]
        for op in ops[1:]:
            result = torch.kron(result, op)
        return result

class CNOTGate(QuantumGate):
    """CNOT门"""
    def __init__(self, n_qubits: int, control_qubit: int, target_qubit: int):
        super().__init__(n_qubits)
        self.control_qubit = control_qubit
        self.target_qubit = target_qubit

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        device = state.device
        cnot_matrix = self._construct_cnot_matrix(device, state.dtype)
        return torch.matmul(cnot_matrix, state.unsqueeze(-1)).squeeze(-1)

    def _construct_cnot_matrix(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        dim = 2 ** self.n_qubits
        cnot_matrix = torch.zeros((dim, dim), device=device, dtype=dtype)
        for i in range(dim):
            control_bit = (i >> (self.n_qubits - 1 - self.control_qubit)) & 1
            if control_bit == 1:
                target_flipped = i ^ (1 << (self.n_qubits - 1 - self.target_qubit))
                cnot_matrix[target_flipped, i] = 1
            else:
                cnot_matrix[i, i] = 1
        return cnot_matrix

class QuantumFeatureEncoder(nn.Module):
    """量子特征编码器"""
    def __init__(self, feature_dim: int, n_qubits: int):
        super().__init__()
        self.feature_dim = feature_dim
        self.n_qubits = n_qubits
        self.state_dim = 2 ** n_qubits
        self.feature_proj = nn.Linear(feature_dim, self.state_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        projected = self.feature_proj(features)
        angles = projected * math.pi
        amplitudes = torch.cos(angles) + 1j * torch.sin(angles)
        norm = torch.sqrt(torch.sum(torch.abs(amplitudes) ** 2, dim=-1, keepdim=True))
        quantum_state = amplitudes / (norm + 1e-8)
        return quantum_state

class QuantumTaskIdentifier(nn.Module):
    """量子任务识别器 - 基于锚点的自监督聚类，支持EMA和锚点分离损失，支持PQK"""
    def __init__(self, feature_dim: int = 768, n_qubits: int = 6, n_layers: int = 3, max_tasks: int = 10,
                 anchors_per_task: int = 3, ema_decay: float = 0.999, use_pqk: bool = False, n_projectors: int = 4):
        super().__init__()
        self.feature_dim = feature_dim
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.max_tasks = max_tasks
        self.anchors_per_task = anchors_per_task
        self.state_dim = 2 ** n_qubits
        self.ema_decay = ema_decay
        self.use_pqk = use_pqk
        self.n_projectors = n_projectors

        self.encoder = QuantumFeatureEncoder(feature_dim, n_qubits)

        self.quantum_layers = nn.ModuleList()
        for layer in range(n_layers):
            layer_gates = nn.ModuleList()
            for qubit in range(n_qubits):
                layer_gates.append(ParameterizedQuantumGate(n_qubits, qubit, 'RY'))
                layer_gates.append(ParameterizedQuantumGate(n_qubits, qubit, 'RZ'))
            for qubit in range(n_qubits - 1):
                layer_gates.append(CNOTGate(n_qubits, qubit, qubit + 1))
            self.quantum_layers.append(layer_gates)

        self.ema_quantum_layers = nn.ModuleList()
        for layer in range(n_layers):
            ema_layer_gates = nn.ModuleList()
            for qubit in range(n_qubits):
                ema_layer_gates.append(ParameterizedQuantumGate(n_qubits, qubit, 'RY'))
                ema_layer_gates.append(ParameterizedQuantumGate(n_qubits, qubit, 'RZ'))
            for qubit in range(n_qubits - 1):
                ema_layer_gates.append(CNOTGate(n_qubits, qubit, qubit + 1))
            self.ema_quantum_layers.append(ema_layer_gates)

        # 初始化EMA参数
        self._init_ema_params()

        # EMA参数不参与梯度计算
        for ema_layer in self.ema_quantum_layers:
            for gate in ema_layer:
                for param in gate.parameters():
                    param.requires_grad = False

        # ========== PQK 相关组件 ==========
        if self.use_pqk:
            # 可学习的投影算子（测量基）
            # 每个投影算子是一个 state_dim x state_dim 的复数矩阵
            self.projectors = nn.ParameterList([
                nn.Parameter(torch.randn(self.state_dim, self.state_dim, dtype=torch.complex64) * 0.1)
                for _ in range(n_projectors)
            ])

            # 投影算子的权重
            self.projector_weights = nn.Parameter(torch.ones(n_projectors) / n_projectors)

            print(f"Using PQK with {n_projectors} projectors")
        else:
            print("Using standard fidelity-based quantum identifier")

        # 任务锚点存储 [task_id][anchor_id] -> quantum_state
        self.register_buffer('task_anchors', torch.zeros(max_tasks, anchors_per_task, self.state_dim, dtype=torch.complex64))
        self.register_buffer('anchor_counts', torch.zeros(max_tasks, anchors_per_task))
        self.register_buffer('task_active', torch.zeros(max_tasks, dtype=torch.bool))

        # 训练期间的样本统计（每个epoch重置）
        self.register_buffer('epoch_sample_counts', torch.zeros(max_tasks, anchors_per_task))

        # 当前活跃任务ID
        self.current_task_id = -1

    def _init_ema_params(self):
        """初始化EMA参数，复制当前参数到EMA模块"""
        with torch.no_grad():
            for layer_idx in range(self.n_layers):
                for gate_idx in range(len(self.quantum_layers[layer_idx])):
                    current_gate = self.quantum_layers[layer_idx][gate_idx]
                    ema_gate = self.ema_quantum_layers[layer_idx][gate_idx]

                    # 复制参数
                    if hasattr(current_gate, 'theta') and hasattr(ema_gate, 'theta'):
                        ema_gate.theta.data.copy_(current_gate.theta.data)

    def update_ema(self):
        """更新EMA参数，在每次训练步骤后调用"""
        with torch.no_grad():
            for layer_idx in range(self.n_layers):
                for gate_idx in range(len(self.quantum_layers[layer_idx])):
                    current_gate = self.quantum_layers[layer_idx][gate_idx]
                    ema_gate = self.ema_quantum_layers[layer_idx][gate_idx]

                    # EMA更新公式: ema_param = ema_decay * ema_param + (1 - ema_decay) * current_param
                    if hasattr(current_gate, 'theta') and hasattr(ema_gate, 'theta'):
                        ema_gate.theta.data.mul_(self.ema_decay).add_(
                            current_gate.theta.data, alpha=1 - self.ema_decay
                        )

    def set_task_id(self, task_id: int):
        """设置当前任务ID"""
        self.current_task_id = task_id

    def forward_with_ema(self, features, use_ema: bool = False):
        """使用EMA参数进行前向传播，用于评估旧任务性能"""
        quantum_state = self.encoder(features['features'])
        current_state = quantum_state

        # 选择使用当前参数还是EMA参数
        layers_to_use = self.ema_quantum_layers if use_ema else self.quantum_layers

        # 通过量子层
        for layer_gates in layers_to_use:
            for gate in layer_gates:
                current_state = gate(current_state)

        return current_state

    def forward(self, features, task_id, mode):
        """
        前向传播
        Args:
            features: 输入特征 [B, feature_dim]
            task_id: 当前任务ID（训练时使用）
            mode: 'training' 或 'inference'
        """
        quantum_state = self.encoder(features)
        current_state = quantum_state

        # 通过量子层
        for layer_gates in self.quantum_layers:
            for gate in layer_gates:
                current_state = gate(current_state)

        if mode == 'training' and task_id is not None:
            # 训练模式：更新当前任务的锚点
            self._update_task_anchors(current_state, task_id)
            return current_state

        elif mode == 'inference':
            # 推理模式：计算与所有锚点的保真度
            predicted_tasks, confidences = self._compute_anchor_fidelity(current_state)
            return predicted_tasks, confidences

        return current_state

    def _update_task_anchors(self, quantum_states: torch.Tensor, task_id: int):
        """更新任务锚点 - 自监督聚类"""
        with torch.no_grad():
            self.task_active[task_id] = True

            batch_size = quantum_states.size(0)

            for sample_idx in range(batch_size):
                sample_state = quantum_states[sample_idx]

                # 找到最接近的锚点进行更新
                if self.anchor_counts[task_id].sum() == 0:
                    # 初始化第一个锚点
                    self.task_anchors[task_id, 0] = sample_state
                    self.anchor_counts[task_id, 0] = 1
                    self.epoch_sample_counts[task_id, 0] += 1
                else:
                    # 计算与现有锚点的保真度
                    fidelities = []
                    for anchor_idx in range(self.anchors_per_task):
                        if self.anchor_counts[task_id, anchor_idx] > 0:
                            anchor = self.task_anchors[task_id, anchor_idx]
                            fidelity = self._compute_fidelity(sample_state.unsqueeze(0), anchor.unsqueeze(0))
                            fidelities.append(fidelity.item())
                        else:
                            fidelities.append(-1)  # 未使用的锚点

                    max_fidelity = max([f for f in fidelities if f >= 0], default=0)

                    # 如果保真度较低，创建新锚点；否则更新现有锚点
                    if max_fidelity < 0.7 and (self.anchor_counts[task_id] == 0).any():
                        # 创建新锚点
                        empty_anchor_indices = (self.anchor_counts[task_id] == 0).nonzero(as_tuple=True)[0]
                        if len(empty_anchor_indices) > 0:
                            empty_anchor_idx = empty_anchor_indices[0].item()
                            self.task_anchors[task_id, empty_anchor_idx] = sample_state
                            self.anchor_counts[task_id, empty_anchor_idx] = 1
                            self.epoch_sample_counts[task_id, empty_anchor_idx] += 1
                    else:
                        # 更新最接近的锚点 - 使用EMA更新
                        valid_fidelities = [f for f in fidelities if f >= 0]
                        if len(valid_fidelities) > 0:
                            best_anchor_idx = fidelities.index(max(valid_fidelities))
                            alpha = 0.1  # 学习率
                            updated_anchor = (
                                (1 - alpha) * self.task_anchors[task_id, best_anchor_idx] +
                                alpha * sample_state
                            )
                            norm = torch.norm(updated_anchor) + 1e-8  # 防止除零
                            self.task_anchors[task_id, best_anchor_idx] = updated_anchor / norm
                            # self.task_anchors[task_id, best_anchor_idx] = (
                            #     (1 - alpha) * self.task_anchors[task_id, best_anchor_idx] +
                            #     alpha * sample_state
                            # )
                            # 只在epoch级别统计样本数
                            self.epoch_sample_counts[task_id, best_anchor_idx] += 1

    def reset_epoch_counts(self, task_id: int):
        """重置指定任务的epoch样本计数"""
        self.epoch_sample_counts[task_id] = 0

    def reset_anchor_counts_for_task(self, task_id: int):
        """重置指定任务的锚点计数 - 在每个epoch开始时调用"""
        # 只重置计数，不重置锚点位置
        active_anchors = (self.anchor_counts[task_id] > 0).sum().item()
        if active_anchors > 0:
            # 保持活跃锚点的状态，但重置计数为1（表示该锚点存在）
            for anchor_idx in range(self.anchors_per_task):
                if self.anchor_counts[task_id, anchor_idx] > 0:
                    self.anchor_counts[task_id, anchor_idx] = 1

    def _compute_anchor_fidelity(self, quantum_states: torch.Tensor):
        """计算与所有任务锚点的保真度"""
        batch_size = quantum_states.size(0)
        predicted_tasks = torch.zeros(batch_size, dtype=torch.long, device=quantum_states.device)
        confidences = torch.zeros(batch_size, device=quantum_states.device)

        # 如果只有一个任务或没有任务，直接返回任务0和高置信度
        active_tasks = torch.sum(self.task_active).item()
        if active_tasks <= 1:
            predicted_tasks.fill_(0)
            confidences.fill_(0.9)  # 给一个较高的默认置信度
            return predicted_tasks, confidences

        for sample_idx in range(batch_size):
            sample_state = quantum_states[sample_idx:sample_idx+1]
            max_fidelity = -1
            best_task = 0

            # 遍历所有活跃任务的锚点
            for task_id in range(self.max_tasks):
                if not self.task_active[task_id]:
                    continue

                # 计算与该任务所有锚点的最大保真度
                task_max_fidelity = 0
                for anchor_idx in range(self.anchors_per_task):
                    if self.anchor_counts[task_id, anchor_idx] > 0:
                        anchor = self.task_anchors[task_id, anchor_idx:anchor_idx+1]
                        fidelity = self._compute_fidelity(sample_state, anchor)
                        task_max_fidelity = max(task_max_fidelity, fidelity.item())

                if task_max_fidelity > max_fidelity:
                    max_fidelity = task_max_fidelity
                    best_task = task_id

            predicted_tasks[sample_idx] = best_task
            confidences[sample_idx] = max(max_fidelity, 0.1)  # 确保最小置信度

        return predicted_tasks, confidences

    def _compute_fidelity(self, state1: torch.Tensor, state2: torch.Tensor):
        """计算两个量子态的保真度或PQK核"""
        if self.use_pqk:
            return self._compute_pqk_kernel(state1, state2)
        else:
            return self._compute_standard_fidelity(state1, state2)

    def _compute_standard_fidelity(self, state1: torch.Tensor, state2: torch.Tensor):
        """标准保真度计算：|<ψ1|ψ2>|²"""
        # 归一化
        state1 = state1 / (torch.norm(state1, dim=-1, keepdim=True) + 1e-8)
        state2 = state2 / (torch.norm(state2, dim=-1, keepdim=True) + 1e-8)

        # 计算保真度 |<ψ1|ψ2>|²
        overlap = torch.sum(torch.conj(state1) * state2, dim=-1)
        fidelity = torch.abs(overlap) ** 2
        return torch.mean(fidelity)

    def _compute_pqk_kernel(self, state1: torch.Tensor, state2: torch.Tensor):
        """PQK (Projected Quantum Kernel) 计算

        K(ψ1, ψ2) = Σ_i w_i * |<ψ1|P_i|ψ2>|²

        其中 P_i 是可学习的投影算子，w_i 是权重
        """
        # 归一化
        state1 = state1 / (torch.norm(state1, dim=-1, keepdim=True) + 1e-8)
        state2 = state2 / (torch.norm(state2, dim=-1, keepdim=True) + 1e-8)

        # Softmax归一化权重
        weights = torch.softmax(self.projector_weights, dim=0)

        kernel_value = 0.0
        for i, projector in enumerate(self.projectors):
            # 确保投影算子是厄米的（Hermitian）
            P = (projector + torch.conj(projector.T)) / 2

            # 计算 <ψ1|P|ψ2>
            # state1: [B, state_dim], P: [state_dim, state_dim], state2: [B, state_dim]
            # 先计算 P|ψ2>
            P_state2 = torch.matmul(state2, P.T)  # [B, state_dim]

            # 然后计算 <ψ1|P|ψ2>
            overlap = torch.sum(torch.conj(state1) * P_state2, dim=-1)  # [B]

            # 取模平方并加权
            projected_fidelity = torch.abs(overlap) ** 2
            kernel_value += weights[i] * projected_fidelity

        return torch.mean(kernel_value)

    def predict_task(self, features: torch.Tensor, threshold: float = 0.5):
        """预测任务ID"""
        predicted_tasks, confidences = self.forward(features, task_id=None, mode='inference')
        # 降低阈值，并且在只有一个任务时直接返回任务0
        if self.task_active.sum() <= 1:
            # 如果只有一个或没有活跃任务，直接预测为任务0
            predicted_tasks.fill_(0)
        else:
            # 低置信度的设为当前最新任务
            unknown_mask = confidences < threshold
            latest_task = torch.sum(self.task_active).item() - 1
            predicted_tasks[unknown_mask] = max(0, latest_task)
        return predicted_tasks, confidences

    def get_task_info(self):
        """获取任务信息统计"""
        info = {}
        for task_id in range(self.max_tasks):
            if self.task_active[task_id]:
                anchor_counts = self.anchor_counts[task_id].cpu().numpy()
                epoch_counts = self.epoch_sample_counts[task_id].cpu().numpy()
                info[f'task_{task_id}'] = {
                    'active_anchors': (anchor_counts > 0).sum(),
                    'total_samples': int(epoch_counts.sum())  # 当前epoch的样本数
                }
        return info


# ============ Tiện ích cho L_QKD / L_s (không sửa lớp gốc) ============

def quantum_state(identifier, feats):
    """Giống QuantumTaskIdentifier.forward nhưng KHÔNG cập nhật anchor: feats [B,768] fp32 -> trạng thái phức [B,2^q]."""
    st = identifier.encoder(feats)
    for layer_gates in identifier.quantum_layers:
        for gate in layer_gates:
            st = gate(st)
    return st


def task_fidelity(identifier, state):
    """p[b, t] = max_a |<state_b | anchor_{t,a}>|^2 trên các anchor đang hoạt động (đúng ngữ nghĩa
    _compute_anchor_fidelity của tác giả, nhưng vector hoá và có gradient). Anchor trống -> 0. Trả [B, max_tasks]."""
    st = state / (torch.norm(state, dim=-1, keepdim=True) + 1e-8)
    anc = identifier.task_anchors
    anc = anc / (torch.norm(anc, dim=-1, keepdim=True) + 1e-8)
    fid = torch.abs(torch.einsum("bs,tas->bta", torch.conj(st), anc)) ** 2
    valid = (identifier.anchor_counts > 0)[None]
    return fid.masked_fill(~valid, 0.0).max(dim=-1).values
