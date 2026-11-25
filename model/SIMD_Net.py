from model.model_utils import *
from model.diffuse_pipeline import SR3Sampler, SR3scheduler


class Backbone(nn.Module):
    def __init__(self, in_channels=1, num_classes=2, hidden_dim = 512, lightweight_decoder=False):
        super().__init__()
        self.encoder = DenseEncoder3D(in_channels)
        self.multi_classifier = MultiScaleClassifier(num_classes=num_classes, hidden_dim=512)
        self.decoder = GatedSkipDecoder(lightweight=lightweight_decoder)
        self.taskshare = TaskSelfAttentionInteraction(512)
        self.roi_pool = ROIPooling(hidden_dim=512)

        self.roi_gate1 = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid(),
        )

        self.roi_gate2 = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid(),
        )
        self.cls_feedback_dropout = nn.Dropout(0.3)
        self.cls_feedback = nn.Linear(hidden_dim, num_classes, bias=False)
        self.cls_feedback1 = nn.Linear(hidden_dim, num_classes, bias=False)
        nn.init.zeros_(self.cls_feedback.weight)
        nn.init.zeros_(self.cls_feedback1.weight)

    def forward(self, x, mask, bb,label=None):
        features = self.encoder(x)  # [f1,f2,f3,f4]
        cls_logits, cls_logits1, cls_feature, cls_feature1 = self.multi_classifier(features)
        seg_logits, coarse_logits, d4, d3 = self.decoder(features)
        coarse_prob = torch.sigmoid(coarse_logits)
        roi_feature = self.roi_pool(features, coarse_prob,decoder_feats=None)

        cls_feature, cls_feature1 = self.taskshare(cls_feature, cls_feature1)

        gate1 = self.roi_gate1(torch.cat([cls_feature, roi_feature], dim=1))
        interacted1 = cls_feature + gate1 * roi_feature
        gate2 = self.roi_gate2(torch.cat([cls_feature1, roi_feature], dim=1))
        interacted2 = cls_feature1 + gate2 * roi_feature

        proir1 = cls_logits + self.cls_feedback(
            self.cls_feedback_dropout(interacted1)
        )
        proir2 = cls_logits1 + self.cls_feedback1(
            self.cls_feedback_dropout(interacted2)
        )

        seg_loss = self.loss(seg_logits, mask, bb) + 0.3 * self.loss(coarse_logits, mask, bb)

        return [proir1, proir2], seg_loss, [interacted1, interacted2, seg_logits]


    def loss(self, pred_logits, target_mask, is_bbox):
        if pred_logits.dim() == 5:
            pred_logits = pred_logits[:, 0]
        if target_mask.dim() == 5:
            target_mask = target_mask[:, 0]
        is_bbox = is_bbox.long()
        mask_not = (is_bbox == 0)
        mask_bbox = (is_bbox == 1)
        loss_sum = pred_logits.sum() * 0.0
        sample_cnt = 0

        if mask_not.any():
            l = F.binary_cross_entropy_with_logits(
                pred_logits[mask_not], target_mask[mask_not], reduction='none'
            )
            l = l.mean(dim=(1, 2, 3))
            loss_sum = loss_sum + l.sum()
            sample_cnt = sample_cnt + l.numel()

        if mask_bbox.any():
            p = pred_logits[mask_bbox]
            t = target_mask[mask_bbox]

            p_h = p.amax(dim=2)
            t_h = (t.amax(dim=2) > 0).float()
            l_h = F.binary_cross_entropy_with_logits(p_h, t_h, reduction='none')
            l_h = l_h.mean(dim=(1, 2))

            p_w = p.amax(dim=3)
            t_w = (t.amax(dim=3) > 0).float()
            l_w = F.binary_cross_entropy_with_logits(p_w, t_w, reduction='none')
            l_w = l_w.mean(dim=(1, 2))

            l = (l_h + l_w) / 2
            loss_sum = loss_sum + l.sum()
            sample_cnt = sample_cnt + l.numel()

        if sample_cnt == 0:
            return pred_logits.sum() * 0.0

        return loss_sum / sample_cnt


class ConditionalModel(nn.Module):
    def __init__(self, feature_dim=512,y_dim=2):
        super(ConditionalModel, self).__init__()
        n_steps = 1000 + 1

        self.norm = nn.LayerNorm(feature_dim)
        self.lin1 = ConditionalLinear(y_dim * 2, feature_dim, n_steps)
        self.unetnorm1 = nn.LayerNorm(feature_dim)
        self.lin2 = ConditionalLinear(feature_dim, feature_dim, n_steps)
        self.unetnorm2 = nn.LayerNorm(feature_dim)
        self.lin3 = ConditionalLinear(feature_dim, feature_dim, n_steps)
        self.unetnorm3 = nn.LayerNorm(feature_dim)
        self.lin4 = nn.Linear(feature_dim, y_dim)

    def forward(self, y, t, yhat=None):
        gamma, beta = yhat[1].chunk(2, dim=-1)
        y = torch.cat([y, yhat[0]], dim=-1)
        y = self.lin1(y, t)
        y = self.unetnorm1(y)
        y = F.softplus(y)
        y = ((y *gamma)+beta)+y
        y = self.lin2(y, t)
        y = self.unetnorm2(y)
        y = F.softplus(y)
        y = self.lin3(y, t)
        y = self.unetnorm3(y)
        y = F.softplus(y)
        y = self.lin4(y)
        return y


class SIMD(nn.Module):
    def __init__(self, feature_dim=512*2, in_channels=1, num_classes=2,
                 num_timesteps = 1000, test_num_timesteps = 10, hiddden_dim=512):
        super(SIMD, self).__init__()

        self.num_timesteps = num_timesteps
        self.test_num_timesteps = test_num_timesteps

        self.aux = Backbone(in_channels=in_channels, num_classes=num_classes, lightweight_decoder=False)

        self.condmlp = ConditionalModel(feature_dim=feature_dim)
        self.condmlp1 = ConditionalModel(feature_dim=feature_dim)

        self.DiffSampler = SR3Sampler(
            model=self.condmlp,
            scheduler=SR3scheduler(),
        )
        self.DiffSampler1 = SR3Sampler(
            model=self.condmlp1,
            scheduler=SR3scheduler(),
        )
        self.DiffSampler.scheduler.set_timesteps(self.test_num_timesteps)
        self.DiffSampler1.scheduler.set_timesteps(self.test_num_timesteps)

        self.gamma_beta_net1 = nn.Sequential(
            nn.Linear(hiddden_dim, feature_dim*2),
            nn.SiLU(),
        )
        self.gamma_beta_net2 = nn.Sequential(
            nn.Linear(hiddden_dim, feature_dim*2),
            nn.SiLU(),
        )
        self.norm = nn.LayerNorm(hiddden_dim)
        self.norm1 = nn.LayerNorm(hiddden_dim)

    def forward(self, data, mask, is_box, labels=None):
        batch_size = data.size(0)
        y_aux, seg_loss, fea = self.aux(data, mask, is_box)
        y_0_aux, y_1_aux = y_aux[0].softmax(dim=1), y_aux[1].softmax(dim=1)

        y_0_batch = (F.one_hot(labels[:,0],num_classes=2).float())
        y_1_batch = (F.one_hot(labels[:,1],num_classes=2).float())
        t = torch.randint(0, self.num_timesteps, (batch_size,), device=y_0_batch.device).long()
        e0 = torch.randn_like(y_0_batch).to(y_0_batch.device)
        e1 = torch.randn_like(y_0_batch).to(y_0_batch.device)

        y0_t_batch = self.DiffSampler.scheduler.add_noise(y_0_batch, timesteps=t, noise=e0)
        y1_t_batch = self.DiffSampler1.scheduler.add_noise(y_1_batch, timesteps=t, noise=e1)

        fea0 = self.norm(fea[0])
        fea1 = self.norm1(fea[1])

        gamma_beta1 = self.gamma_beta_net1(fea0)  # (B, 2*D)
        gamma_beta2 = self.gamma_beta_net2(fea1)  # (B, 2*D)

        y_0_aux0 = [y_0_aux,gamma_beta1]
        y_1_aux1 = [y_1_aux, gamma_beta2]
        output0 = self.condmlp(y0_t_batch, t, y_0_aux0)
        output1 = self.condmlp1(y1_t_batch, t, y_1_aux1)
        loss = ((e0 - output0).square().mean() + (e1 - output1).square().mean() + 0.8 * seg_loss
                + 0.5 * (compute_mmd(e0, output0) + compute_mmd(e1, output1)))
        return y_aux, loss

    def test(self, data, mask, is_box):
        torch.manual_seed(52)
        torch.cuda.manual_seed_all(52)
        y_aux, _, fea = self.aux(data, mask, is_box)  # y_aux: [logits_task0, logits_task1]
        fea0 = self.norm(fea[0])
        fea1 = self.norm1(fea[1])
        gamma_beta1 = self.gamma_beta_net1(fea0)  # (B, 2*D)
        gamma_beta2 = self.gamma_beta_net2(fea1)  # (B, 2*D)
        y_0_hat1 = y_aux[0].softmax(dim=1)
        y_0_hat11 = [y_0_hat1,gamma_beta1]
        y_0_hat2 = y_aux[1].softmax(dim=1)
        y_0_hat21 = [y_0_hat2, gamma_beta2]
        yT = torch.rand_like(y_0_hat1)

        pred1 = self.DiffSampler.sample_high_res1(yT, conditions=y_0_hat11)
        pred2 = self.DiffSampler1.sample_high_res1(yT, conditions=y_0_hat21)

        return [pred1, pred2]


if __name__ == '__main__':
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    B, C, D, H, W = 2, 1, 32, 256, 256
    images = torch.randn(B, C, D, H, W).to(device)
    mask = torch.ones(B, C, D, H, W).to(device)
    is_box = torch.ones(B,).to(device)
    labels = torch.ones(B, 2).long().to(device)

    model = SIMD().to(device)
    result, loss = model.forward(images, mask, is_box, labels)

    print(result[0][0].shape)
    print(result[0][1].shape)
    print(loss)
