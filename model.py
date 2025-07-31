import torch
from torch import nn as nn

class CrossAttention(nn.Module):
    """
    query: Text, key, value: Image
    """
    def __init__(self, dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key_value, key_value_attention_mask=None):
        key_padding_mask = (1 - key_value_attention_mask.long()).bool() if key_value_attention_mask is not None else None
        # query: (32, 332, 768) (B, N_q, D), key_value: (32, 197, 768) (B, N_kv, D)
        attn_output, _ = self.cross_attn(query=query, key=key_value, value=key_value, key_padding_mask=key_padding_mask)  # attn_output: (32, 332, 768)
        output = self.norm(query + self.dropout(attn_output))
        return output   # (32, 332, 768)

class BiCrossAttention(nn.Module):
    def __init__(self, dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.text_to_image_attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.image_to_text_attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True)

        self.norm_text = nn.LayerNorm(dim)
        self.norm_image = nn.LayerNorm(dim)

        self.dropout = nn.Dropout(dropout)

    def forward(self, text_feats, image_feats, text_mask=None, image_mask=None):
        # Text attends to image
        img_key_padding_mask = (1 - image_mask.long()).bool() if image_mask is not None else None
        t2i_output, _ = self.text_to_image_attn(query=text_feats, key=image_feats, value=image_feats, key_padding_mask=img_key_padding_mask)
        text_enhanced = self.norm_text(text_feats + self.dropout(t2i_output))   # (B, Text_len, 768)

        # Image attends to text
        text_key_padding_mask = (1 - text_mask.long()).bool() if text_mask is not None else None
        i2t_output, _ = self.image_to_text_attn(query=image_feats, key=text_feats, value=text_feats, key_padding_mask=text_key_padding_mask)
        image_enhanced = self.norm_image(image_feats + self.dropout(i2t_output))    # (B, patch_num, 768)

        return text_enhanced, image_enhanced
    
class VitBertCrossAttetion(nn.Module):
    def __init__(self, vit, bert, num_labels):
        super(VitBertCrossAttetion, self).__init__()
        self.vit = vit
        self.bert = bert
        self.num_labels = num_labels
        config = vit.config
        self.dropout = nn.Dropout(0.1)
        self.cross_attention = CrossAttention(dim=config.hidden_size, num_heads=8)
        self.classifier = nn.Linear(config.hidden_size, num_labels)

    def forward(self, text, text_attention, vilt_img):
        # Text features
        text_hidden_states = self.bert(
            input_ids=text,
            attention_mask=text_attention
        )[0]  # (32, 332, 768)->(B, text_len, embed_dim)

        # Image features
        outputs = self.vit(pixel_values=vilt_img)
        img_hidden_states = outputs[0]  # (32, 197, 768)->(B, patch_num, embed_dim)
        # Cross Attention: text attends to image

        fused_features = self.cross_attention(query=text_hidden_states, key_value=img_hidden_states, 
                                              key_value_attention_mask=torch.ones((img_hidden_states.shape[0], img_hidden_states.shape[1]), dtype=torch.long, device=img_hidden_states.device)) # (8, 298, 768)
        # Mean pooling over fused text tokens
        fused_mean = torch.sum(fused_features * text_attention[:, :, None], dim=1) / \
                     torch.sum(text_attention, dim=1)[:, None]
        logits = self.classifier(self.dropout(fused_mean))
        return logits
    
class VitBertConcat(nn.Module):
    def __init__(self, vit, bert, num_labels):
        super(VitBertConcat, self).__init__()
        self.vit = vit
        self.bert = bert
        self.num_labels = num_labels
        config = vit.config
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(config.hidden_size * 2, num_labels)

    def forward(self, text, text_attention, vilt_img):
        # Text features
        text_hidden_states = self.bert(
            input_ids=text,
            attention_mask=text_attention
        )[0]  # (32, 332, 768)->(B, text_len, embed_dim)

        # Image features
        outputs = self.vit(pixel_values=vilt_img)
        img_hidden_states = outputs[0]  # (B, patch_num, embed_dim)
        # img_states = img_hidden_states[:, 1:, :]
        img_mask = torch.ones((img_hidden_states.shape[0], img_hidden_states.shape[1], 1), dtype=torch.float, device=img_hidden_states.device)
        
        # Mean pooling over fused text tokens
        img_mean = (img_hidden_states * img_mask).sum(1) / img_mask.sum(1)
        text_mean = torch.sum(text_hidden_states * text_attention[:, :, None], dim=1) / \
                     torch.sum(text_attention, dim=1)[:, None]
        mix_fitures = torch.cat([img_mean, text_mean], dim=-1)
        logits = self.classifier(mix_fitures)
        return logits

class VitBertBiAttetion(nn.Module):
    def __init__(self, vit, bert, num_labels):
        super(VitBertBiAttetion, self).__init__()
        self.vit = vit
        self.bert = bert
        self.num_labels = num_labels
        config = vit.config
        self.dropout = nn.Dropout(0.1)
        self.bi_attention = BiCrossAttention(dim=config.hidden_size, num_heads=8)
        self.classifier = nn.Linear(config.hidden_size * 2, num_labels)

    def forward(self, text, text_attention, vilt_img):
        # Text features
        text_hidden_states = self.bert(
            input_ids=text,
            attention_mask=text_attention
        )[0]  # (32, 332, 768)->(B, text_len, embed_dim)

        # Image features
        outputs = self.vit(pixel_values=vilt_img)
        img_hidden_states = outputs[0]  # (32, 197, 768)->(B, patch_num, embed_dim)
        text_mask = text_attention
        image_mask = torch.ones((img_hidden_states.shape[0], img_hidden_states.shape[1]), dtype=torch.long, device=img_hidden_states.device)
        enhanced_text, enhanced_image = self.bi_attention(text_hidden_states, img_hidden_states, text_mask=text_mask, image_mask=image_mask)
        # Mean pooling
        text_mask = text_mask.unsqueeze(-1)  # (B, text_len, 1)
        # image_patch_features = enhanced_image[:, 1:, :]
        # image_patch_mask = torch.ones((image_patch_features.shape[0], image_patch_features.shape[1], 1), dtype=torch.float, device=image_patch_features.device)
        image_mask = image_mask.unsqueeze(-1)
        text_feat = (enhanced_text * text_mask).sum(1) / text_mask.sum(1)  # (B, hidden_dim)
        image_feat = (enhanced_image * image_mask).sum(1) / image_mask.sum(1)  # (B, hidden_dim)

        # concat two modalities
        fused_feat = torch.cat([image_feat, text_feat], dim=-1)  # (B, 2 * hidden_dim)

        # dropout -> classifier
        logits = self.classifier(self.dropout(fused_feat))
        return logits

class EnhancedVitBertAdd(nn.Module):
    def __init__(self, vit, bert, num_labels: int):
        super(EnhancedVitBertAdd, self).__init__()
        self.vit = vit
        self.bert = bert
        self.num_labels = num_labels
        config = vit.config
        self.hidden_size = config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(self.hidden_size, num_labels)

    def forward(self, main_text_input_ids, main_text_attention_mask, id_text_input_ids, id_text_attention_mask, pixel_values):
        # Output shape: (B, L_main, hidden_size)
        main_text_hidden_states = self.bert(
            input_ids=main_text_input_ids,
            attention_mask=main_text_attention_mask
        )[0]
        # Output shape: (B, L_id, hidden_size)
        id_text_hidden_states = self.bert(
            input_ids=id_text_input_ids,
            attention_mask=id_text_attention_mask
        )[0]
        # Output shape: (B, N_patch, hidden_size) - N_patch includes the [CLS] token patch
        vit_outputs = self.vit(pixel_values=pixel_values)
        img_hidden_states = vit_outputs.last_hidden_state # Use last_hidden_state for sequence of patches
        ######################## Add new part ########################
        id_enhanced_img_hidden_states = torch.cat([img_hidden_states, id_text_hidden_states], dim=1)
        batch_size = img_hidden_states.shape[0]
        num_vit_tokens = img_hidden_states.shape[1] # N_patch
        device = img_hidden_states.device
        vit_token_mask = torch.ones((batch_size, num_vit_tokens), dtype=torch.long, device=device)
        combined_image_id_mask = torch.cat([vit_token_mask, id_text_attention_mask], dim=1)
        combined_image_id_mask = combined_image_id_mask.unsqueeze(-1).float()  # (B, N_patch + L_id, 1)
        ########################## End of new part ########################
        # enhanced_img_mask = torch.ones((id_enhanced_img_hidden_states.shape[0], id_enhanced_img_hidden_states.shape[1], 1), dtype=torch.float, device=id_enhanced_img_hidden_states.device)
        img_mean = (id_enhanced_img_hidden_states * combined_image_id_mask).sum(1) / combined_image_id_mask.sum(1)  # (B, hidden_dim)

        main_text_mask_float = main_text_attention_mask.unsqueeze(-1).float() # (B, L_main, 1)
        text_mean = (main_text_hidden_states * main_text_mask_float).sum(1) / main_text_mask_float.sum(1)  # (B, hidden_dim)

        fused_mean = (img_mean + text_mean) / 2  # (B, hidden_dim)
        logits = self.classifier(self.dropout(fused_mean))
        return logits

class EnhancedVitBertConcat(nn.Module):
    def __init__(self, vit, bert, num_labels: int):
        super(EnhancedVitBertConcat, self).__init__()
        self.vit = vit
        self.bert = bert
        self.num_labels = num_labels
        config = vit.config
        self.hidden_size = config.hidden_size
        self.dropout = nn.Dropout(0.1)
        # self.id_image_cross_attention = CrossAttention(dim=self.hidden_size, num_heads=8)
        self.classifier = nn.Linear(self.hidden_size * 2, num_labels)

    def forward(self, main_text_input_ids, main_text_attention_mask, id_text_input_ids, id_text_attention_mask, pixel_values):
        # Output shape: (B, L_main, hidden_size)
        main_text_hidden_states = self.bert(
            input_ids=main_text_input_ids,
            attention_mask=main_text_attention_mask
        )[0]
        # Output shape: (B, L_id, hidden_size)
        id_text_hidden_states = self.bert(
            input_ids=id_text_input_ids,
            attention_mask=id_text_attention_mask
        )[0]
        # Output shape: (B, N_patch, hidden_size) - N_patch includes the [CLS] token patch
        vit_outputs = self.vit(pixel_values=pixel_values)
        img_hidden_states = vit_outputs.last_hidden_state # Use last_hidden_state for sequence of patches
        ######################## Add new part ########################
        id_enhanced_img_hidden_states = torch.cat([img_hidden_states, id_text_hidden_states], dim=1)
        batch_size = img_hidden_states.shape[0]
        num_vit_tokens = img_hidden_states.shape[1] # N_patch
        device = img_hidden_states.device
        vit_token_mask = torch.ones((batch_size, num_vit_tokens), dtype=torch.long, device=device)
        combined_image_id_mask = torch.cat([vit_token_mask, id_text_attention_mask], dim=1)
        combined_image_id_mask = combined_image_id_mask.unsqueeze(-1).float()  # (B, N_patch + L_id, 1)
        ########################## End of new part ########################
        # enhanced_img_mask = torch.ones((id_enhanced_img_hidden_states.shape[0], id_enhanced_img_hidden_states.shape[1], 1), dtype=torch.float, device=id_enhanced_img_hidden_states.device)
        img_mean = (id_enhanced_img_hidden_states * combined_image_id_mask).sum(1) / combined_image_id_mask.sum(1)  # (B, hidden_dim)

        main_text_mask_float = main_text_attention_mask.unsqueeze(-1).float() # (B, L_main, 1)
        text_mean = (main_text_hidden_states * main_text_mask_float).sum(1) / main_text_mask_float.sum(1)  # (B, hidden_dim)

        fused_mean = torch.cat([img_mean, text_mean], dim=-1)  # (B, 2 * hidden_dim)
        logits = self.classifier(self.dropout(fused_mean))
        return logits

class EnhancedVitBertCrossAttetion(nn.Module):
    def __init__(self, vit, bert, num_labels: int):
        super(EnhancedVitBertCrossAttetion, self).__init__()
        self.vit = vit
        self.bert = bert
        self.num_labels = num_labels
        config = vit.config
        self.hidden_size = config.hidden_size
        self.dropout = nn.Dropout(0.1)
        
        # self.id_image_cross_attention = CrossAttention(dim=self.hidden_size, num_heads=8)
        self.main_cross_attention = CrossAttention(dim=self.hidden_size, num_heads=8)

        self.classifier = nn.Linear(self.hidden_size, num_labels)

    def forward(self, main_text_input_ids, main_text_attention_mask, id_text_input_ids, id_text_attention_mask, pixel_values):
        # Output shape: (B, L_main, hidden_size)
        main_text_hidden_states = self.bert(
            input_ids=main_text_input_ids,
            attention_mask=main_text_attention_mask
        )[0]
        # Output shape: (B, L_id, hidden_size)
        id_text_hidden_states = self.bert(
            input_ids=id_text_input_ids,
            attention_mask=id_text_attention_mask
        )[0]
        # Output shape: (B, N_patch, hidden_size) - N_patch includes the [CLS] token patch
        vit_outputs = self.vit(pixel_values=pixel_values)
        img_hidden_states = vit_outputs.last_hidden_state # Use last_hidden_state for sequence of patches
        ######################## Add new part ########################
        id_enhanced_img_hidden_states = torch.cat([img_hidden_states, id_text_hidden_states], dim=1)
        batch_size = img_hidden_states.shape[0]
        num_vit_tokens = img_hidden_states.shape[1] # N_patch
        device = img_hidden_states.device
        vit_token_mask = torch.ones((batch_size, num_vit_tokens), dtype=torch.long, device=device)
        combined_image_id_mask = torch.cat([vit_token_mask, id_text_attention_mask], dim=1)
        ########################## End of new part ########################

        # Output shapes: (B, L_main, hidden_size)
        enhanced_main_text = self.main_cross_attention(
            query=main_text_hidden_states,
            key_value=id_enhanced_img_hidden_states,
            key_value_attention_mask=combined_image_id_mask
        )

        main_text_mask_float = main_text_attention_mask.unsqueeze(-1).float() # (B, L_main, 1)
        fused_mean = (enhanced_main_text * main_text_mask_float).sum(1) / main_text_mask_float.sum(1)  # (B, hidden_dim)
        logits = self.classifier(self.dropout(fused_mean))
        return logits

class EnhancedVitBertBiAttetion(nn.Module):
    def __init__(self, vit, bert, num_labels: int):
        super(EnhancedVitBertBiAttetion, self).__init__()
        self.vit = vit
        self.bert = bert
        self.num_labels = num_labels
        config = vit.config
        self.hidden_size = config.hidden_size
        self.dropout = nn.Dropout(0.1)
        
        self.main_bi_attention = BiCrossAttention(dim=self.hidden_size, num_heads=8)

        self.classifier = nn.Linear(self.hidden_size * 2, num_labels)

    def forward(self, main_text_input_ids, main_text_attention_mask, id_text_input_ids, id_text_attention_mask, pixel_values):
        # main_text_hidden_states: (B, L_main, hidden_size)
        main_text_hidden_states = self.bert(
            input_ids=main_text_input_ids,
            attention_mask=main_text_attention_mask
        )[0]
        # id_text_hidden_states: (B, L_id, hidden_size)
        id_text_hidden_states = self.bert(
            input_ids=id_text_input_ids,
            attention_mask=id_text_attention_mask
        )[0]
        # img_hidden_states: (B, N_patch, hidden_size) - N_patch includes the [CLS] token patch
        vit_outputs = self.vit(pixel_values=pixel_values)
        img_hidden_states = vit_outputs.last_hidden_state # Use last_hidden_state for sequence of patches

        ######################## Add new part ########################
        id_enhanced_img_hidden_states = torch.cat([img_hidden_states, id_text_hidden_states], dim=1)
        batch_size = img_hidden_states.shape[0]
        num_vit_tokens = img_hidden_states.shape[1] # N_patch
        device = img_hidden_states.device
        vit_token_mask = torch.ones((batch_size, num_vit_tokens), dtype=torch.long, device=device)
        combined_image_id_mask = torch.cat([vit_token_mask, id_text_attention_mask], dim=1)
        ########################## End of new part ########################

        enhanced_main_text, enhanced_id_enhanced_image = self.main_bi_attention(
            main_text_hidden_states,
            id_enhanced_img_hidden_states,
            text_mask=main_text_attention_mask, # Pass masks to BiCrossAttention if needed for masking padded tokens
            image_mask=combined_image_id_mask#torch.ones((id_enhanced_img_hidden_states.shape[0], id_enhanced_img_hidden_states.shape[1]), dtype=torch.long, device=id_enhanced_img_hidden_states.device) # Mask for image patches (assuming all patches are valid)
        )

        main_text_mask_float = main_text_attention_mask.unsqueeze(-1).float() # (B, L_main, 1)

        # image_patch_mask_float = torch.ones((enhanced_id_enhanced_image.shape[0], enhanced_id_enhanced_image.shape[1], 1), dtype=torch.float, device=enhanced_id_enhanced_image.device) # (B, N_patch - 1, 1)
        image_patch_mask_float = combined_image_id_mask.unsqueeze(-1).float()
        # Perform mean pooling only on the patch features
        main_text_feat = (enhanced_main_text * main_text_mask_float).sum(1) / main_text_mask_float.sum(1)  # (B, hidden_dim)
        image_feat = (enhanced_id_enhanced_image * image_patch_mask_float).sum(1) / image_patch_mask_float.sum(1)  # (B, hidden_dim)
        # --- End of Modification ---

        # 7. Concatenate the pooled features
        fused_feat = torch.cat([image_feat, main_text_feat], dim=-1)  # (B, 2 * hidden_dim)

        # 8. Dropout and Classifier
        logits = self.classifier(self.dropout(fused_feat))

        return logits