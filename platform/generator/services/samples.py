"""Curated Turkmen sample passages and reference benchmark QA pairs."""
from __future__ import annotations

SAMPLE_TEXTS = [
    {
        "id": "magtymguly",
        "title": "Magtymguly Pyragy — Türkmen klassyky edebiýatynyň beýik şahyry",
        "domain": "literature",
        "content": (
            "Magtymguly Pyragy XVIII asyrda ýaşap geçen beýik türkmen şahyry we akyldarydyr. "
            "Ol 1724-nji ýylda Etrek derýasynyň boýundaky Hajygowşan obasynda dünýä inýär. "
            "Onuň kakasy Döwletmämmet Azady hem tanymal şahyr we alym bolupdyr. "
            "Magtymguly ilkinji bilimini kakasyndan alyp, soňra Halajyň Idris baba medresesinde, "
            "Buharanyň Gögeldaş we Hywanyň Şirgazy medreselerinde okapdyr. "
            "Şahyr öz goşgularynda türkmen halkynyň agzybirligini, watançylygy, ahlak arassalygyny we "
            "ynsanperwerligi wasp edipdir. Ol arap we pars sözleriniň köp ulanylýan döwründe "
            "türkmen edebi dilini halkyň gepleşik diline ýakynlaşdyrypdyr. "
            "Magtymgulynyň «Türkmeniň», «Gökdepe», «Il biläni» ýaly goşgulary häzirki günde hem "
            "uly söýgi bilen okalýar."
        ),
        "reference_questions": [
            "Magtymguly Pyragy haçan we nirede dünýä inipdir?",
            "Magtymguly ilkinji bilimini kimden alypdyr we haýsy medreselerde okapdyr?",
            "Magtymguly türkmen edebi dilini ösdürmekde nähili goşant goşupdyr?",
        ],
    },
    {
        "id": "garagum",
        "title": "Garagum çöli we onuň tebigy aýratynlyklary",
        "domain": "geography",
        "content": (
            "Garagum çöli Merkezi Aziýanyň iň uly çöllükleriniň biri bolup, Türkmenistanyň "
            "çäginiň takmynan 70 göterimini tutýar. Onuň meýdany 350 müň inedördül kilometrden gowrakdyr. "
            "Garagumda tomus aýlary örän yssy we gurak bolýar, howanyň temperaturasy kölegede 45-50 gradusa "
            "çenli ýetip bilýär. Gyş aýlary bolsa gysga, ýöne käwagt aýazly geçýär. "
            "Çölüň ösümlik dünýäsi gurakçylyga uýgunlaşan sazak, gandym, çerkez we ýandak ýaly ösümliklerden ybaratdyr. "
            "Garagum derýasy çölüň günorta böleginden geçip, ekerançylyk ýerlerini suwarmakda we "
            "şäherleri agyz suwy bilen üpjün etmekde möhüm ähmiýete eýedir."
        ),
        "reference_questions": [
            "Garagum çöli Türkmenistanyň çäginiň näçe göterimini tutýar?",
            "Garagum çölünde haýsy gurakçylyga çydamly ösümlikler ösýär?",
            "Garagum derýasynyň esasy ähmiýeti nämeden ybarat?",
        ],
    },
    {
        "id": "ahalteke",
        "title": "Ahalteke bedewi — Türkmen halkynyň milli buýsanjy",
        "domain": "culture",
        "content": (
            "Ahalteke bedewleri dünýäniň iň gadymy we arassa ganly at tohumlarynyň biridir. "
            "Bu bedewler müňlerçe ýylyň dowamynda türkmen seýisleriniň zähmeti netijesinde kemala gelipdir. "
            "Ahalteke atlary inçe we uzyn boýny, ýalpyldawuk tüýi, ýyndamlygy hem-de çydamlylygy bilen tapawutlanýar. "
            "1935-nji ýylda türkmen çapyksuwarlary Ahalteke bedewlerinde Aşgabatdan Moskwa çenli "
            "4300 kilometr aralygy 84 günde geçip, bu tohumyň ajaýyp çydamlylygyny bütin dünýä subut edipdirler. "
            "Türkmenistanda her ýylyň aprel aýynyň soňky ýekşenbesinde Türkmen bedewiniň milli baýramy bellenilýär."
        ),
        "reference_questions": [
            "Ahalteke bedewleri haýsy daşky we fiziki aýratynlyklary bilen tapawutlanýar?",
            "1935-nji ýylda geçirilen atly ýörişde haýsy aralyk näçe günde geçilipdir?",
            "Türkmen bedewiniň milli baýramy haçan bellenilýär?",
        ],
    },
    {
        "id": "gadymy_merw",
        "title": "Gadymy Merw — Beýik Ýüpek ýolunyň merkezlerinden biri",
        "domain": "history",
        "content": (
            "Gadymy Merw häzirki Mary welaýatynyň Baýramaly şäheriniň golaýynda ýerleşýän taryhy şäherdir. "
            "Ol orta asyrlarda Beýik Ýüpek ýolunyň iň iri söwda, ylym we medeniýet merkezleriniň biri bolupdyr. "
            "XII asyrda Seljukly döwletiniň paýtagty bolan Merw şäherinde dünýäniň iň baý kitaphanalarynyň "
            "birnäçesi işläpdir. Meşhur alymlar Omar Haýýam, al-Marwazi we Ýakut al-Hamawi bu ýerde ylmy işler "
            "alyp barypdyrlar. Soltan Sanjaryň kümmeti Merwiň binagärlik sungatynyň iň görnükli ýadygärligidir. "
            "1999-njy ýylda Gadymy Merw ÝUNESKO-nyň Bütindünýä mirasynyň sanawyna girizildi."
        ),
        "reference_questions": [
            "Gadymy Merw häzirki Türkmenistanyň haýsy ýerinde ýerleşýär?",
            "XII asyrda Merw şäheri haýsy döwletiň paýtagty bolupdyr we onda haýsy alymlar işläpdir?",
            "Gadymy Merw haçan ÝUNESKO-nyň Bütindünýä mirasynyň sanawyna girizildi?",
        ],
    },
    {
        "id": "gun_energiyasy",
        "title": "Gün energiýasy we ekologiýa taýdan arassa tehnologiýalar",
        "domain": "science",
        "content": (
            "Gün energiýasy gaýtadan dikeldilýän energiýa çeşmeleriniň iň geljegi uly görnüşleriniň biridir. "
            "Gün panelleri ýagtylyk energiýasyny fotoelektrik hadysasy arkaly gönüden-göni elektrik toguna öwürýär. "
            "Türkmenistanda ýylyň 300 güne golaýy güneşli bolýandygy sebäpli, gün energiýasyny ulanmak üçin "
            "örän amatly tebigy şertler bar. Bu tehnologiýa kömür we nebit ýaly gazylyp alynýan ýangyçlaryň "
            "ulanylyşyny azaltmaga, şeýle hem atmosfera bölünip çykýan kömürturşy gazyny peseltmäge kömek edýär."
        ),
        "reference_questions": [
            "Gün panelleri ýagtylyk energiýasyny nähili usul bilen elektrik toguna öwürýär?",
            "Näme üçin Türkmenistanda gün energiýasyny ulanmak üçin amatly şertler bar?",
            "Gün energiýasyny ulanmagyň ekologiýa taýdan nähili peýdasy bar?",
        ],
    },
]


def get_sample_by_id(sample_id: str):
    for item in SAMPLE_TEXTS:
        if item["id"] == sample_id:
            return item
    return None
