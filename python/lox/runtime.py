from __future__ import annotations
import abc
from dataclasses import dataclass, field
from typing import Callable
from lox.ast import Function
from lox import env, interpreter
from lox.errors import LoxRuntimeError
from lox.tokens import Token

type Value = interpreter.Value
type Env = env.Env[Value]


class LoxCallable(abc.ABC):
    """Interface para objetos que podem ser chamados (funções, métodos, classes)"""

    arity: int  # Propriedade que retorna o número de argumentos esperados pela função/classe.

    @abc.abstractmethod
    def call(
        self, env: Env, arguments: list[Value]
    ) -> (
        Value
    ):  # É passado o interpretador caso a classe que o implementa call() precise dele. Tb é fornecido a lista de valores dos argumentos avaliados.
        ...


@dataclass(eq=False)
class NativeFunction(LoxCallable):
    function: Callable[..., Value]
    arity: int

    def call(self, env: Env, arguments: list[Value]) -> Value:
        return self.function(*arguments)

    def __str__(self) -> str:
        return "<native fn>"


@dataclass(eq=False)
class LoxFunction(LoxCallable):
    declaration: Function
    closure: Env
    is_initializer: bool = False

    @property
    def arity(
        self,
    ) -> int:  # verifica a quantidade parâmetros passado pra função -> aridade
        return len(self.declaration.params)

    def call(self, env: Env, arguments: list[Value]) -> Value:
        """Os parâmetros são essenciais para as funções, especialmente pelo fato de que uma função encapsula seus parâmetros — nenhum outro código fora da função pode vê-los. Isso significa que cada função tem seu próprio ambiente onde armazena essas variáveis.

        Além disso, esse ambiente deve ser criado dinamicamente. Cada chamada de função recebe seu próprio ambiente. Caso contrário, a recursão falharia. Se houver múltiplas chamadas para a mesma função ocorrendo simultaneamente, cada uma precisa de seu próprio ambiente, mesmo que todas sejam chamadas para a mesma função.
        """
        env = (
            self.closure.push()
        )  # Cria um novo ambiente que é um filho do ambiente de fechamento da função.
        for param, arg in zip(
            self.declaration.params, arguments
        ):  # Associa cada parâmetro ao argumento correspondente no novo ambiente.
            env[param.lexeme] = (
                arg  # Define o valor do parâmetro no ambiente da função.
            )
        try:
            for (
                stmt
            ) in self.declaration.body:  # Executa o corpo da função no novo ambiente.
                interpreter.exec(stmt, env)
        except LoxReturn as result:
            if (
                self.is_initializer
            ):  # Se a função for um inicializador, sempre retorna "this".
                return self.closure.get_at(0, "this")
            return result.value
        except RecursionError:  # Captura erros de recursão excessiva.
            msg = "Stack overflow."
            raise LoxRuntimeError(msg, self.declaration.name)
        if (
            self.is_initializer
        ):  # Se a função for um inicializador, sempre retorna "this".
            return self.closure.get_at(0, "this")

    def bind(self, instance: LoxInstance) -> LoxFunction:
        env = self.closure.push()
        env["this"] = instance
        return LoxFunction(self.declaration, env, self.is_initializer)

    def __str__(
        self,
    ) -> str:  # Retorna uma representação em string da função. Exemplo: print(add(1,2))
        return f"<fn {self.declaration.name.lexeme}>"


class LoxReturn(Exception):
    def __init__(self, value):
        super().__init__()
        self.value = value


@dataclass(eq=False)
class LoxClass(LoxCallable):
    name: str
    superclass: LoxClass | None = None
    methods: dict[str, LoxFunction] = field(default_factory=dict)

    @property
    def arity(self) -> int:
        init = self.find_method("init")
        if init is None:
            return 0
        return init.arity

    def __str__(self) -> str:
        return self.name

    def call(self, env: Env, arguments: list[Value]) -> LoxInstance:
        instance = LoxInstance(self)
        init = self.find_method("init")
        if init is not None:
            init.bind(instance).call(env, arguments)
        return instance

    def find_method(self, name: str) -> LoxFunction | None:
        if method := self.methods.get(name):
            return method
        if self.superclass is not None:
            return self.superclass.find_method(name)


@dataclass(eq=False)
class LoxInstance:
    klass: LoxClass
    fields: dict[str, Value] = field(default_factory=dict)

    def __str__(self) -> str:
        return f"{self.klass.name} instance"

    def get(self, name: Token) -> Value:
        if name.lexeme in self.fields:
            return self.fields[name.lexeme]
        method = self.klass.find_method(name.lexeme)
        if method is not None:
            return method.bind(self)
        raise LoxRuntimeError(f"Undefined property '{name.lexeme}'.", name)

    def set(self, name: Token, value: Value) -> None:
        self.fields[name.lexeme] = value
