

class MiaClasse:
    
    def __init__(self, atr1, atr2):
        self.__atr1 = atr1
        self.__atr2 = atr2
        self.__list = []

    def getAtr1(self):
        return self.__atr1

    def getList(self):
        return self.__list


obj = MiaClasse(1, 2)

print(obj.getAtr1())
print(obj.getList())

print(obj.__atr1)
print(obj.list)
    