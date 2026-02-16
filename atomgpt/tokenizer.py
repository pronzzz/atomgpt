import os
import urllib.request

class CharTokenizer:
    def __init__(self, input_path='input.txt'):
        self.input_path = input_path
        self.vocab_size = 0
        self.stoi = {}
        self.itos = {}
        self.BOS = 0
        
        self.load_vocab()
        
    def load_vocab(self):
        if not os.path.exists(self.input_path):
            print(f"Downloading {self.input_path}...")
            url = 'https://raw.githubusercontent.com/karpathy/makemore/refs/heads/master/names.txt'
            urllib.request.urlretrieve(url, self.input_path)
            
        text = open(self.input_path, 'r').read()
        self.chars = sorted(list(set(text)))
        
        # We need a special token for BOS (Beginning of Sequence / End of Sequence in this context)
        # In microgpt.py, BOS was len(uchars). 
        # Let's clean this up: standard tokens first, then special tokens.
        
        self.stoi = { ch:i for i,ch in enumerate(self.chars) }
        self.itos = { i:ch for i,ch in enumerate(self.chars) }
        
        self.vocab_size = len(self.chars) + 1 # +1 for BOS
        self.BOS = self.vocab_size - 1
        
        # Make sure BOS is not one of the chars
        self.stoi['<BOS>'] = self.BOS
        self.itos[self.BOS] = '<BOS>'
        
    def encode(self, s):
        return [self.stoi[c] for c in s]
        
    def decode(self, ids):
        return ''.join([self.itos.get(i, '') for i in ids])

    def register_token(self, token_str):
        """
        Adds a new token to the vocabulary.
        Returns the new token ID.
        """
        if token_str in self.stoi:
            return self.stoi[token_str]
            
        new_id = self.vocab_size
        self.stoi[token_str] = new_id
        self.itos[new_id] = token_str
        self.vocab_size += 1
        return new_id

    def get_data(self):
        """Returns the dataset as a list of strings."""
        return [l.strip() for l in open(self.input_path).read().strip().split('\n') if l.strip()]
