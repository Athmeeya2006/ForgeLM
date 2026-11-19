"""Entity pools for the synthetic PII generator (train/gen_pii.py).

Obviously synthetic combinations of common given names and surnames from many
regions, plus street, city and domain pools. Any real person with one of these
name combinations is a coincidence; no record of a real person is used.
"""

FIRST_IN = """Aarav Aditi Aditya Akash Akshay Amit Ananya Anika Anil Anjali Ankit Anushka
Arjun Arnav Aryan Ashok Bhavna Chetan Deepa Deepak Devika Dhruv Diya Divya Gaurav
Geeta Harsh Isha Ishaan Jaya Karan Kavya Kiran Krishna Kunal Lakshmi Manish Meera
Mohan Nandini Neha Nikhil Nisha Pooja Pranav Priya Rahul Rajesh Ravi Rhea Rohan
Sanjay Sara Shreya Siddharth Sneha Sunita Suresh Tanvi Tara Uday Varun Vikram Vivek
Yash Zara Farhan Imran Ayesha Fatima Gurpreet Harpreet Manpreet Simran Lavanya Murali
Padma Raghav Sai Srinivas Venkat Yamini Abhishek Shalini Rukmini Thejas Athira Sreya""".split()
FIRST_EA = """Wei Jing Li Ming Hui Xiao Yan Fang Jun Lei Chen Mei Lin Hiro Yuki Haruto Sakura
Kenji Aiko Takeshi Yui Sora Ren Min-jun Seo-yeon Ji-ho Ha-eun Do-yun Soo-ah Minh Linh
Thanh Huong Quang Anh Tuan Somchai Malee Arun Nok Siti Budi Putri Agus Dewi Rizal
Mei-ling Kai Hana Daichi Riko""".split()
FIRST_AF = """Abebe Adaeze Adebayo Aisha Amara Chidi Chiamaka Chinedu Femi Folake Kwame Kofi Ama
Akosua Kwesi Nia Nkechi Obinna Oluwaseun Tunde Wanjiru Kamau Njeri Otieno Zawadi Thabo
Lerato Sipho Naledi Themba Zanele Amani Baraka Fatou Moussa Awa Ibrahima Yaw Efua
Ngozi Emeka Ifeoma Tendai Chipo Farai""".split()
FIRST_EU = """Anna Lukas Leon Mia Emma Hannah Felix Jonas Elias Lena Sofia Clara Matteo Giulia
Francesco Chiara Alessandro Lucia Pablo Carmen Javier Elena Diego Marta Hugo Chloe
Louis Camille Manon Jules Ines Lea Sven Ingrid Lars Astrid Erik Freya Mikkel Maja
Pieter Sanne Daan Femke Tomasz Agnieszka Piotr Kasia Jakub Zofia Dmitri Olga Ivan
Natasha Sergei Katya Andrei Irina Mihai Ioana Nikos Eleni Dimitris Sophia Joao Beatriz
Tiago Mariana Rui Siobhan Niamh Ciaran Aoife Seamus Saoirse Eoin Gareth Rhys Bronwyn
Ffion Callum Isla Morag Hamish José Zoë Søren Łukasz Renée Agnès Björn Jürgen""".split()
FIRST_LA = """Santiago Valentina Mateo Camila Sebastian Isabella Alejandro Gabriela Daniela
Andres Paula Carlos Juliana Ricardo Fernanda Luis Mariana Jorge Ximena Emilio Renata
Rafael Catalina Joaquin Lucia""".split()
FIRST_ME = """Omar Layla Yusuf Noor Hassan Mariam Ali Fatima Karim Leila Tariq Yasmin Ahmed Huda
Mehmet Elif Emre Zeynep Can Ayse Reza Shirin Dariush Parisa Avi Noa Yael Eitan Tamar""".split()
FIRST_AN = """James Mary John Patricia Robert Jennifer Michael Linda David Elizabeth William
Barbara Richard Susan Joseph Jessica Thomas Sarah Charles Karen Christopher Lisa Daniel
Nancy Matthew Betty Anthony Sandra Mark Ashley Donald Kimberly Steven Emily Paul Donna
Andrew Michelle Joshua Carol Kenneth Amanda Kevin Melissa Brian Deborah George Stephanie
Timothy Rebecca Ronald Laura Jason Helen Edward Sharon Jeffrey Cynthia Ryan Kathleen
Jacob Amy Gary Angela Nicholas Shirley Eric Brenda Jonathan Emma Larry Olivia Justin
Ethan Ava Noah Grace Liam Chloe Mason Lily Logan Zoe Owen Ella Caleb Harper Aiden Bella
Wyatt Avery Hunter Madison Tyler Riley Brandon Hailey Dylan Aubrey Connor Brooklyn""".split()
FIRSTS = {"in": FIRST_IN, "ea": FIRST_EA, "af": FIRST_AF, "eu": FIRST_EU,
          "la": FIRST_LA, "me": FIRST_ME, "an": FIRST_AN}

LAST_IN = """Sharma Verma Gupta Patel Iyer Iyengar Reddy Rao Nair Menon Pillai Kulkarni
Deshpande Joshi Kapoor Malhotra Mehta Shah Desai Chatterjee Banerjee Mukherjee Bose
Ghosh Das Sen Singh Kaur Gill Sandhu Agarwal Bansal Jain Saxena Mishra Tiwari Pandey
Dubey Yadav Chauhan Rathore Naidu Krishnan Subramanian Venkatesh Raman Hegde Shetty
Kamath Pai Bhat Kashyap Chowdhury Siddiqui Khan Qureshi Ansari Thakur Bhatt Trivedi
Chaudhary Prasad Varma Ramachandran Nambiar""".split()
LAST_EA = """Wang Li Zhang Liu Chen Yang Huang Zhao Wu Zhou Xu Sun Ma Zhu Hu Guo Lin He Gao
Tanaka Suzuki Takahashi Watanabe Ito Yamamoto Nakamura Kobayashi Kato Yoshida Sato Kim
Lee Park Choi Jung Kang Cho Yoon Jang Lim Nguyen Tran Le Pham Hoang Phan Vu Dang Bui
Wongsakul Srisai Santoso Wijaya Halim Tan Lim Ong Goh Chua""".split()
LAST_AF = """Okafor Adeyemi Okonkwo Mensah Boateng Owusu Asante Kamau Mwangi Otieno Ochieng
Njoroge Abebe Tesfaye Haile Dlamini Nkosi Ndlovu Mokoena Khumalo Diallo Traore Ndiaye
Toure Keita Adebayo Balogun Eze Nwosu Chukwu Mutasa Moyo Banda Phiri Achieng""".split()
LAST_EU = """Muller Schmidt Schneider Fischer Weber Meyer Wagner Becker Hoffmann Schulz Rossi
Russo Ferrari Esposito Bianchi Romano Colombo Garcia Martinez Lopez Gonzalez Rodriguez
Fernandez Sanchez Perez Martin Bernard Dubois Thomas Robert Richard Petit Durand Leroy
Moreau Laurent Jansen Visser Bakker Smit Kowalski Nowak Wisniewski Wojcik Ivanov
Petrov Smirnov Popescu Ionescu Papadopoulos Silva Santos Ferreira Pereira Costa
Andersen Nielsen Hansen Johansson Larsson Lindqvist Eriksson Murphy Kelly Byrne
Walsh O'Brien O'Connor McCarthy Gallagher Jones Davies Evans Llewellyn MacDonald Campbell
Stewart Fraser van der Berg De la Cruz Müller Øvergaard Łukaszewicz García Dupré""".split()
LAST_AN = """Smith Johnson Williams Brown Jones Miller Davis Wilson Anderson Taylor Moore
Jackson White Harris Thompson Clark Lewis Robinson Walker Young Allen King Wright Scott
Hill Green Adams Baker Nelson Carter Mitchell Roberts Turner Phillips Campbell Parker
Collins Edwards Stewart Morris Rogers Reed Cook Morgan Bell Cooper Richardson Cox Howard
Ward Peterson Gray James Watson Brooks Kelly Sanders Price Bennett Wood Barnes Ross
Henderson Coleman Jenkins Perry Powell Long Patterson Hughes Flores Washington Butler""".split()
LASTS = {"in": LAST_IN, "ea": LAST_EA, "af": LAST_AF, "eu": LAST_EU,
         "la": LAST_EU, "me": LAST_EU + LAST_IN, "an": LAST_AN}
# "van der Berg" / "De la Cruz" were split by .split(); rebuild multi-word ones
LAST_EU = [x for x in LAST_EU if x not in ("van", "der", "Berg", "De", "la", "Cruz")] + \
          ["van der Berg", "De la Cruz", "van Dijk", "de Vries", "di Stefano"]
LASTS["eu"] = LAST_EU
LASTS["la"] = LAST_EU + ["Hernandez", "Ramirez", "Torres", "Vargas", "Castillo",
                         "Mendoza", "Rojas", "Morales", "Ortiz", "Gutierrez"]
LASTS["me"] = ["Haddad", "Khalil", "Nasser", "Mansour", "Aziz", "Rahman", "Hosseini",
               "Karimi", "Yilmaz", "Demir", "Kaya", "Sahin", "Cohen", "Levi",
               "Mizrahi", "Friedman", "Abdullah", "Hamdan", "Saleh", "Farouk"]

TITLES = ["Dr.", "Mr.", "Ms.", "Mrs.", "Prof.", "Dr", "Mr", "Ms", "Shri", "Smt.", "Sir"]

US_STREETS = """Maple Oak Cedar Pine Elm Birch Willow Ash Spruce Walnut Chestnut Sycamore
Lake Hill Park Washington Lincoln Jefferson Madison Franklin Highland Sunset River
Church Main Market Spring Ridge Meadow Forest Valley Mill""".split()
US_STREET_TYPE = ["St", "Ave", "Rd", "Blvd", "Ln", "Dr", "Way", "Ct", "Pl", "Ter",
                  "Street", "Avenue", "Road", "Lane", "Drive"]
US_CITIES = """Springfield Riverton Fairview Franklin Greenville Bristol Clinton Madison
Georgetown Salem Arlington Ashland Burlington Dayton Dover Hudson Kingston Lebanon
Milton Newport Oxford Portland Richmond Trenton Austin Denver Seattle Boston Phoenix""".split()
US_STATES = ["CA", "NY", "TX", "WA", "IL", "MA", "CO", "OR", "GA", "NC", "AZ", "FL",
             "OH", "PA", "MI", "NJ", "VA", "MN"]

IN_CITIES = ["Mumbai", "Bengaluru", "Hyderabad", "Chennai", "Pune", "Delhi", "New Delhi",
             "Kolkata", "Ahmedabad", "Jaipur", "Lucknow", "Kochi", "Indore", "Bhopal",
             "Chandigarh", "Nagpur", "Coimbatore", "Visakhapatnam", "Mysuru", "Gurugram",
             "Noida", "Thiruvananthapuram", "Vadodara", "Surat", "Patna"]
IN_STATES = ["Maharashtra", "Karnataka", "Telangana", "Tamil Nadu", "Kerala", "Gujarat",
             "Rajasthan", "Uttar Pradesh", "West Bengal", "Delhi", "Haryana", "Punjab"]
IN_AREAS = ["MG Road", "Sector 21", "Anna Nagar", "Banjara Hills", "Koramangala",
            "Indiranagar", "Jubilee Hills", "Andheri West", "Bandra East", "Salt Lake",
            "Gachibowli", "Whitefield", "HSR Layout", "Velachery", "Kothrud", "Powai",
            "Malviya Nagar", "Vasant Kunj", "Hitech City", "Madhapur", "Jayanagar",
            "T Nagar", "Adyar", "Viman Nagar", "Baner"]
IN_BUILDINGS = ["Sai Residency", "Green Park Apartments", "Lakeview Towers", "Shanti Niwas",
                "Prestige Shantiniketan", "Sunrise Enclave", "Gokul Dham", "Ashirwad Villa",
                "Royal Palms", "Krishna Kunj"]

UK_STREETS = ["High Street", "Station Road", "Church Lane", "Victoria Road", "Green Lane",
              "Manor Road", "Park Avenue", "Queens Road", "King Street", "Mill Lane",
              "Baker Street", "Elm Grove", "Kingsway"]
UK_TOWNS = ["London", "Manchester", "Leeds", "Bristol", "Cardiff", "Edinburgh", "Glasgow",
            "Belfast", "Oxford", "Cambridge", "York", "Bath", "Brighton", "Norwich"]
UK_POSTAREAS = ["SW1A", "EC1V", "M1", "LS1", "BS8", "CF10", "EH1", "G2", "BT1", "OX1",
                "CB2", "YO1", "BA1", "BN1", "NR2", "N1", "SE15", "W1D"]

EU_ADDR = [  # (street, city, postcode format)
    ("Hauptstraße", "Berlin", "1{0:04d}"), ("Bahnhofstraße", "München", "8{0:04d}"),
    ("Rue de la Paix", "Paris", "750{1:02d}"), ("Rue Victor Hugo", "Lyon", "690{1:02d}"),
    ("Via Roma", "Milano", "201{1:02d}"), ("Calle Mayor", "Madrid", "280{1:02d}"),
    ("Kerkstraat", "Amsterdam", "10{1:02d} AB"), ("Rua Augusta", "Lisboa", "1100-{1:03d}"),
    ("ulica Długa", "Gdańsk", "80-{1:03d}"), ("Storgatan", "Stockholm", "111 {1:02d}"),
]

EMAIL_DOMAINS = ["gmail.com", "outlook.com", "yahoo.com", "proton.me", "icloud.com",
                 "hotmail.com", "fastmail.com", "rediffmail.com", "yahoo.co.in",
                 "zoho.com", "gmx.de", "web.de", "orange.fr", "libero.it", "mail.ru",
                 "qq.com", "163.com", "naver.com", "acme.com", "example.com",
                 "example.org", "contoso.com", "initech.io", "globex.co.uk",
                 "university.edu", "iiit.ac.in", "company.in", "startup.dev"]

BANKS_IFSC = ["HDFC", "ICIC", "SBIN", "AXIS", "KOTAK", "PUNB", "BARB", "CNRB", "UBIN",
              "IDIB", "YESB", "INDB"]
IBAN_BANKS = [("GB", "WEST", 14), ("GB", "BARC", 14), ("DE", "", 18), ("FR", "", 23),
              ("NL", "ABNA", 10), ("ES", "", 20), ("IT", "X", 22)]
