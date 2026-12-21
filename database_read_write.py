import os
from functools import lru_cache

from sqlalchemy import Integer, String, create_engine
from sqlalchemy.orm import Session, declarative_base, mapped_column, sessionmaker

from constants import DB_DIR

Base = declarative_base()


class Book(Base):
    __tablename__ = "BOOK"
    id = mapped_column(Integer, primary_key=True, autoincrement=True)
    filename = mapped_column(String(255), nullable=False)
    file_hash = mapped_column(String(64), unique=True, index=True, nullable=False)


class Sentence(Base):
    __tablename__ = "SENTENCE"
    id = mapped_column(Integer, primary_key=True, autoincrement=True)
    book_id = mapped_column(Integer)
    sentence = mapped_column(String(1000))


class Context(Base):
    __tablename__ = "CONTEXT"
    id = mapped_column(Integer, primary_key=True, autoincrement=True)
    sentence_id = mapped_column(Integer)
    context = mapped_column(String(2000))


class QAPair(Base):
    __tablename__ = "QA_PAIR"
    id = mapped_column(Integer, primary_key=True, autoincrement=True)
    book_id = mapped_column(Integer)
    source_sentence_id = mapped_column(Integer)
    context = mapped_column(String(2500))
    question = mapped_column(String(500))
    answer = mapped_column(String(500))


@lru_cache(maxsize=None)
def _get_session_factory(db_name: str) -> sessionmaker[Session]:
    os.makedirs(DB_DIR, exist_ok=True)
    engine = create_engine(f"sqlite:///{DB_DIR}/{db_name}.db")
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)


def get_sqlite_session(db_name: str) -> Session:
    return _get_session_factory(db_name)()
