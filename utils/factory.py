def get_model(model_name, args):
    name = model_name.lower()

    if name == 'naming2learn' :
        from models.naming2learn import Learner
        return Learner(args)

    
    else:
        assert 0
