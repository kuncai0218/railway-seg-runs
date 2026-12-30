# -*- coding: utf-8 -*-
"""在 snt_1127_clean 的副本上加三个开关：hstay_nos0（只留保持分）、hdir_nos0（只留有向转移分）、h0_nos0（只接一张共用转移表）。原有各模式的行为不变。
python -I -X utf8 den_module_patch_1230.py <副本目录>"""
import sys, hashlib
from pathlib import Path
D = Path(sys.argv[1]); H = lambda b: hashlib.sha256(b.replace(b'\r\n', b'\n')).hexdigest(); done = []; assert D.name != 'snt_1127_clean', '不要直接改原目录，先复制一份'
def edit(name, want, pairs, new=None):
    f = D / name; b = f.read_bytes(); assert H(b) == want, (name, '不是 snt_1127_clean 里的那一版', H(b)); s = b.replace(b'\r\n', b'\n').decode('utf8')
    for a, c in pairs: assert s.count(a) == 1, (name, s.count(a), a); s = s.replace(a, c)
    q = s.encode('utf8'); assert new is None or H(q) == new, (name, '改后的指纹不对', H(q)); done.append((f, q, H(q)))
M = '"h0", "hdir", "h1", "h2", "h3", "h3_nos0"'; N = '"h0", "h0_nos0", "hdir", "hdir_nos0", "hstay_nos0", "h1", "h2", "h3", "h3_nos0"'
edit('normalcy_crf.py', 'df068d3819d5b7b3b9c9a33e3f092779d1aebedaf3118d993633418585a2a115', [
    (f'assert mode in ({M})', f'assert mode in ({N})'),
    ('        if mode == "h3_nos0":\n            self.loc_enc', '        if mode.endswith("_nos0"):\n            self.loc_enc'),
    ('        elif mode in ("h2", "h3", "h3_nos0"):\n', '        elif mode in ("h2", "h3", "h3_nos0", "hdir_nos0", "hstay_nos0"):\n'),
    ('            if mode in ("h3", "h3_nos0"):\n', '            if mode in ("h3", "h3_nos0", "hdir_nos0", "hstay_nos0"):\n'),
    ('            nn.init.zeros_(self.dir_head[-1].bias)\n\n        if mode == "hdir":', '            nn.init.zeros_(self.dir_head[-1].bias)\n            # build everything first, then drop the unused parts, so the kept parts start from the same weights as h3_nos0\n            if mode == "hdir_nos0":\n                del self.norm_trunk, self.norm_shared_mu, self.norm_shared_lv, self.norm_cls_mu, self.norm_cls_lv, self.stay_scale_raw\n            elif mode == "hstay_nos0":\n                del self.dir_head, self.ep_witness_raw\n\n        if mode == "hdir":'),
    ('        if self.mode == "h3_nos0":\n            B, T, _, H, W = d.shape', '        if self.mode.endswith("_nos0"):\n            B, T, _, H, W = d.shape'),
    ('        elif self.mode == "h0":\n', '        elif self.mode in ("h0", "h0_nos0"):\n'),
    ('        elif self.mode == "hdir":\n', '        elif self.mode in ("hdir", "hdir_nos0"):\n'),
    ('            stay_pot = stay_scale * ll_stay + self.stay_bias.view(1, 1, K, 1, 1)\n\n            dir_in = torch.cat([h0, h1, h1 - h0, de, tmap], dim=1)\n            E_dir = self.dir_head(dir_in).view(B, T - 1, K, K, H, W)\n            u_w = self._witness_scores(u_loc)\n            ep_w = self.ep_witness_scale * (\n                u_w[:, :-1, :, None, :, :] + u_w[:, 1:, None, :, :, :]\n            )\n',
     '            stay_pot = stay_scale * ll_stay + self.stay_bias.view(1, 1, K, 1, 1)\n\n            if self.mode == "hstay_nos0":\n                E_dir = ep_w = 0.0\n            else:\n                dir_in = torch.cat([h0, h1, h1 - h0, de, tmap], dim=1)\n                E_dir = self.dir_head(dir_in).view(B, T - 1, K, K, H, W)\n                u_w = self._witness_scores(u_loc)\n                ep_w = self.ep_witness_scale * (\n                    u_w[:, :-1, :, None, :, :] + u_w[:, 1:, None, :, :, :]\n                )\n')])
edit('snt_model.py', '09a96eecc36403fea1988b9211a27c4171c1fafb4420ef44f9e1b23bf849f373', [('assert head_mode in ("none", "h0", "hdir", "h1", "h2", "h3", "h3_nos0")', f'assert head_mode in ("none", {N})')])
edit('train_snt.py', '9f885b76750ade4bc8ca6c0791ab1e31eb9c8ba70ff5fccee757b87a5ca5a75c', [('choices=["none", "h0", "hdir", "h1", "h2", "h3", "h3_nos0"]', f'choices=["none", {N}]')])
for f, q, h in done: f.write_bytes(q); print('OK', f.name, h)
