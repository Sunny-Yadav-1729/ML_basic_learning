head = int(input("Enter no of head : "))
leg = int(input("Enter no of leg : "))
# dog = head
# ch  = True
# co = 1
# while dog >= 0 :
#     if (dog * 4 > leg):
#         dog-=1
#         continue
    
#     if ( (leg  -  dog*4) == (head-dog)*2  ):
#         ch = False
#         print("Dog  :",dog," Chiken : ",head-dog)
#         break
    
#     dog-=1
# if ch :
#     print("Cant decribe")

if (leg - (2*head))%2 == 0 :
    dog = int((leg - (2*head))/2)
    chicken = head - dog
    print("Dog  :",dog," Chiken : ",head-dog)
else :
    print("cant'describe")
    