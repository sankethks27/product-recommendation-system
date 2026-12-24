"""Rebuild the whole offline product recommendation experiment from the original archive."""
from src.prepare import prepare
from src.model import fit_and_save
from src.predict import load_models,make_examples
from src.visualize import main as plot
def main():
    _,train,val,test,catalog,_=prepare();fit_and_save(train,val,test,catalog)
    r,m,_=load_models();make_examples(r,m,catalog);plot()
    print('Rebuilt all analysis and example recommendations.')
if __name__=='__main__':main()
