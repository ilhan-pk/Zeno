import sys, numpy as np
C, E, H = 24, 16, 192          # context, embedding, hidden sizes
text = open('data.txt', encoding='utf-8').read()
chars = sorted(set(text)); V = len(chars); ix = {c:i for i,c in enumerate(chars)}

def forward(p, X):
    x = p['e'][X].reshape(len(X), -1)
    h = np.tanh(x @ p['w1'] + p['b1'])
    z = h @ p['w2'] + p['b2']
    z -= z.max(1, keepdims=True)
    q = np.exp(z); q /= q.sum(1, keepdims=True)
    return x, h, q

def train(steps=4000):
    r = np.random.default_rng(1)
    p = {'e':r.normal(0,.5,(V,E)), 'w1':r.normal(0,.1,(C*E,H)), 'b1':np.zeros(H),
         'w2':r.normal(0,.1,(H,V)), 'b2':np.zeros(V)}
    X, Y = [], []
    lines = text.strip().split('\n')
    for q, a in zip(lines[::2], lines[1::2]):   # same start as in chat
        s = '\n'*C + q + '\n' + a + '\n'
        for i in range(C + len(q) + len('\nzeno: '), len(s)):
            X.append([ix[c] for c in s[i-C:i]]); Y.append(ix[s[i]])
    X, Y = np.array(X), np.array(Y)
    m = {k:0*v for k,v in p.items()}; v = {k:0*a for k,a in p.items()}
    for t in range(1, steps+1):
        b = r.integers(0, len(Y), 64)
        x, h, q = forward(p, X[b])
        loss = -np.log(q[np.arange(64), Y[b]] + 1e-9).mean()
        d = q; d[np.arange(64), Y[b]] -= 1; d /= 64
        dh = (d @ p['w2'].T) * (1 - h*h)
        g = {'w2':h.T@d, 'b2':d.sum(0), 'w1':x.T@dh, 'b1':dh.sum(0), 'e':np.zeros_like(p['e'])}
        np.add.at(g['e'], X[b], (dh @ p['w1'].T).reshape(64, C, E))
        for k in p:
            m[k] = .9*m[k] + .1*g[k]; v[k] = .999*v[k] + .001*g[k]**2
            p[k] -= .003 * (m[k]/(1-.9**t)) / (np.sqrt(v[k]/(1-.999**t)) + 1e-8)
        if t % 500 == 0: print('step', t, 'loss', round(float(loss), 3))
    np.savez('zeno.npz', **p)

def chat(msg, p):
    s = '\n'*C + f'user: {msg.lower()}\nzeno: '; out = ''
    while len(out) < 80:
        ids = [ix.get(c, ix[' ']) for c in s[-C:]]
        c = chars[int(forward(p, np.array([ids]))[2][0].argmax())]
        if c == '\n': break
        s += c; out += c
    return out

if __name__ == '__main__':
    if sys.argv[1:] == ['train']: train()
    else:
        p = dict(np.load('zeno.npz'))
        while (m := input('you: ')) != 'exit': print('zeno:', chat(m, p))
