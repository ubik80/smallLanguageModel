import chromadb
from sqlalchemy import Column, Integer, String, create_engine, ForeignKey
from sqlalchemy.orm import Session, declarative_base, relationship
from sqlalchemy.testing.schema import mapped_column

Base = declarative_base()


class Sentence(Base):
    __tablename__ = 'SENTENCE'
    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    sentence = Column(String, nullable=False)
    context = relationship('Context', back_populates='sentence')


class Context(Base):
    __tablename__ = 'CONTEXT'
    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    context = Column(String, nullable=False)
    sentence_id = mapped_column(ForeignKey('SENTENCE.id'), unique=True)
    sentence = relationship('Sentence', back_populates='context')


def get_sqlite_session(db_name):
    engine = create_engine(f'sqlite:///{db_name}.db')
    Base.metadata.create_all(engine)
    session = Session(engine)
    return session


def get_chroma_collection(db_name, collection_name):
    client = chromadb.PersistentClient(path=db_name)
    collection = client.get_collection(collection_name)
    return collection


if __name__ == '__main__':
    x = get_sqlite_session('trash')
    new_sentence = Sentence(sentence = 'abc')
    #y = x.add(new_sentence)
    #z = x.add(Context(context= 'def', sentence_id=y.id))
    pass


