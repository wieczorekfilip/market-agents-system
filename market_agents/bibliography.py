from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Ref:
    id: str
    short: str
    citation: str
    kind: str = "peer"
    doi: str = ""
    thesis: int | None = None

    @property
    def official(self):
        return self.thesis is not None

    def full(self):
        return self.citation + (f" https://doi.org/{self.doi}" if self.doi else "")


def _r(id, short, citation, kind="peer", doi="", thesis=None):
    return Ref(id, short, citation, kind, doi, thesis)


_REFS = [
    _r("brock1992", "Brock i in. 1992",
       "Brock, W., Lakonishok, J., & LeBaron, B. (1992). Simple technical trading rules and the stochastic properties of "
       "stock returns. The Journal of Finance, 47(5), 1731–1764.", doi="10.1111/j.1540-6261.1992.tb04681.x", thesis=8),
    _r("moskowitz2012", "Moskowitz i in. 2012",
       "Moskowitz, T. J., Ooi, Y. H., & Pedersen, L. H. (2012). Time series momentum. Journal of Financial Economics, "
       "104(2), 228–250.", doi="10.1016/j.jfineco.2011.11.003", thesis=19),
    _r("jegadeesh1993", "Jegadeesh i Titman 1993",
       "Jegadeesh, N., & Titman, S. (1993). Returns to buying winners and selling losers: Implications for stock market "
       "efficiency. The Journal of Finance, 48(1), 65–91.", doi="10.1111/j.1540-6261.1993.tb04702.x", thesis=15),
    _r("neely2014", "Neely i in. 2014",
       "Neely, C. J., Rapach, D. E., Tu, J., & Zhou, G. (2014). Forecasting the equity risk premium: The role of "
       "technical indicators. Management Science, 60(7), 1772–1791.", doi="10.1287/mnsc.2013.1838"),
    _r("parkirwin2007", "Park i Irwin 2007",
       "Park, C.-H., & Irwin, S. H. (2007). What do we know about the profitability of technical analysis? Journal of "
       "Economic Surveys, 21(4), 786–826.", doi="10.1111/j.1467-6419.2007.00519.x", thesis=22),
    _r("lo2000", "Lo i in. 2000",
       "Lo, A. W., Mamaysky, H., & Wang, J. (2000). Foundations of technical analysis: Computational algorithms, "
       "statistical inference, and empirical implementation. The Journal of Finance, 55(4), 1705–1765.",
       doi="10.1111/0022-1082.00265"),
    _r("sullivan1999", "Sullivan i in. 1999",
       "Sullivan, R., Timmermann, A., & White, H. (1999). Data-snooping, technical trading rule performance, and the "
       "bootstrap. The Journal of Finance, 54(5), 1647–1691.", doi="10.1111/0022-1082.00163", thesis=27),
    _r("zhu2009", "Zhu i Zhou 2009",
       "Zhu, Y., & Zhou, G. (2009). Technical analysis: An asset allocation perspective on the use of moving averages. "
       "Journal of Financial Economics, 92(3), 519–544.", doi="10.1016/j.jfineco.2008.07.002"),
    _r("karpoff1987", "Karpoff 1987",
       "Karpoff, J. M. (1987). The relation between price changes and trading volume: A survey. Journal of Financial "
       "and Quantitative Analysis, 22(1), 109–126.", doi="10.2307/2330874", thesis=17),
    _r("pukelsheim1994", "Pukelsheim 1994",
       "Pukelsheim, F. (1994). The three sigma rule. The American Statistician, 48(2), 88–91.",
       doi="10.1080/00031305.1994.10476030", thesis=24),
    _r("piotroski2000", "Piotroski 2000",
       "Piotroski, J. D. (2000). Value investing: The use of historical financial statement information to separate "
       "winners from losers. Journal of Accounting Research, 38(Suppl.), 1–41.", doi="10.2307/2672906", thesis=23),
    _r("altman1968", "Altman 1968",
       "Altman, E. I. (1968). Financial ratios, discriminant analysis and the prediction of corporate bankruptcy. The "
       "Journal of Finance, 23(4), 589–609.", doi="10.1111/j.1540-6261.1968.tb00843.x", thesis=2),
    _r("altman2017", "Altman i in. 2017",
       "Altman, E. I., Iwanicz-Drozdowska, M., Laitinen, E. K., & Suvas, A. (2017). Financial distress prediction in an "
       "international context: A review and empirical analysis of Altman's Z-score model. Journal of International "
       "Financial Management & Accounting, 28(2), 131–171.", doi="10.1111/jifm.12053", thesis=38),
    _r("famafrench1992", "Fama i French 1992",
       "Fama, E. F., & French, K. R. (1992). The cross-section of expected stock returns. The Journal of Finance, "
       "47(2), 427–465.", doi="10.1111/j.1540-6261.1992.tb04398.x"),
    _r("famafrench1993", "Fama i French 1993",
       "Fama, E. F., & French, K. R. (1993). Common risk factors in the returns on stocks and bonds. Journal of "
       "Financial Economics, 33(1), 3–56.", doi="10.1016/0304-405X(93)90023-5", thesis=11),
    _r("famafrench2015", "Fama i French 2015",
       "Fama, E. F., & French, K. R. (2015). A five-factor asset pricing model. Journal of Financial Economics, "
       "116(1), 1–22.", doi="10.1016/j.jfineco.2014.10.010"),
    _r("novymarx2013", "Novy-Marx 2013",
       "Novy-Marx, R. (2013). The other side of value: The gross profitability premium. Journal of Financial "
       "Economics, 108(1), 1–28.", doi="10.1016/j.jfineco.2013.01.003", thesis=20),
    _r("basu1977", "Basu 1977",
       "Basu, S. (1977). Investment performance of common stocks in relation to their price-earnings ratios: A test "
       "of the efficient market hypothesis. The Journal of Finance, 32(3), 663–682.",
       doi="10.1111/j.1540-6261.1977.tb01979.x", thesis=6),
    _r("campbell2008", "Campbell i in. 2008",
       "Campbell, J. Y., Hilscher, J., & Szilagyi, J. (2008). In search of distress risk. The Journal of Finance, "
       "63(6), 2899–2939.", doi="10.1111/j.1540-6261.2008.01416.x"),
    _r("asness2019", "Asness i in. 2019",
       "Asness, C. S., Frazzini, A., & Pedersen, L. H. (2019). Quality minus junk. Review of Accounting Studies, "
       "24(1), 34–112.", doi="10.1007/s11142-018-9470-2"),
    _r("bhandari1988", "Bhandari 1988",
       "Bhandari, L. C. (1988). Debt/equity ratio and expected common stock returns: Empirical evidence. The Journal "
       "of Finance, 43(2), 507–528.", doi="10.1111/j.1540-6261.1988.tb03952.x"),
    _r("ou1989", "Ou i Penman 1989",
       "Ou, J. A., & Penman, S. H. (1989). Financial statement analysis and the prediction of stock returns. Journal "
       "of Accounting and Economics, 11(4), 295–329.", doi="10.1016/0165-4101(89)90017-7"),
    _r("liu2002", "Liu i in. 2002",
       "Liu, J., Nissim, D., & Thomas, J. (2002). Equity valuation using multiples. Journal of Accounting Research, "
       "40(1), 135–172.", doi="10.1111/1475-679X.00042"),
    _r("alford1992", "Alford 1992",
       "Alford, A. W. (1992). The effect of the set of comparable firms on the accuracy of the price-earnings "
       "valuation method. Journal of Accounting Research, 30(1), 94–108.", doi="10.2307/2491093"),
    _r("bhojraj2002", "Bhojraj i Lee 2002",
       "Bhojraj, S., & Lee, C. M. C. (2002). Who is my peer? A valuation-based approach to the selection of "
       "comparable firms. Journal of Accounting Research, 40(2), 407–439.", doi="10.1111/1475-679X.00054"),
    _r("famafrench1997", "Fama i French 1997",
       "Fama, E. F., & French, K. R. (1997). Industry costs of equity. Journal of Financial Economics, 43(2), "
       "153–193.", doi="10.1016/S0304-405X(96)00896-3"),
    _r("bates1969", "Bates i Granger 1969",
       "Bates, J. M., & Granger, C. W. J. (1969). The combination of forecasts. Operational Research Quarterly, "
       "20(4), 451–468.", doi="10.2307/3008764"),
    _r("claeskens2016", "Claeskens i in. 2016",
       "Claeskens, G., Magnus, J. R., Vasnev, A. L., & Wang, W. (2016). The forecast combination puzzle: A simple "
       "theoretical explanation. International Journal of Forecasting, 32(3), 754–762.",
       doi="10.1016/j.ijforecast.2015.12.005", thesis=9),
    _r("clemen1989", "Clemen 1989",
       "Clemen, R. T. (1989). Combining forecasts: A review and annotated bibliography. International Journal of "
       "Forecasting, 5(4), 559–583.", doi="10.1016/0169-2070(89)90012-5", thesis=10),
    _r("dawes1979", "Dawes 1979",
       "Dawes, R. M. (1979). The robust beauty of improper linear models in decision making. American Psychologist, "
       "34(7), 571–582.", doi="10.1037/0003-066X.34.7.571"),
    _r("demiguel2009", "DeMiguel i in. 2009",
       "DeMiguel, V., Garlappi, L., & Uppal, R. (2009). Optimal versus naive diversification: How inefficient is the "
       "1/N portfolio strategy? The Review of Financial Studies, 22(5), 1915–1953.", doi="10.1093/rfs/hhm075"),
    _r("smith2009", "Smith i Wallis 2009",
       "Smith, J., & Wallis, K. F. (2009). A simple explanation of the forecast combination puzzle. Oxford Bulletin "
       "of Economics and Statistics, 71(3), 331–355.", doi="10.1111/j.1468-0084.2008.00541.x"),
    _r("henry2008", "Henry 2008",
       "Henry, E. (2008). Are investors influenced by how earnings press releases are written? Journal of Business "
       "Communication, 45(4), 363–407.", doi="10.1177/0021943608319388", thesis=14),
    _r("tetlock2007", "Tetlock 2007",
       "Tetlock, P. C. (2007). Giving content to investor sentiment: The role of media in the stock market. The "
       "Journal of Finance, 62(3), 1139–1168.", doi="10.1111/j.1540-6261.2007.01232.x"),
    _r("loughran2011", "Loughran i McDonald 2011",
       "Loughran, T., & McDonald, B. (2011). When is a liability not a liability? Textual analysis, dictionaries, and "
       "10-Ks. The Journal of Finance, 66(1), 35–65.", doi="10.1111/j.1540-6261.2010.01625.x"),
    _r("antweiler2004", "Antweiler i Frank 2004",
       "Antweiler, W., & Frank, M. Z. (2004). Is all that talk just noise? The information content of internet stock "
       "message boards. The Journal of Finance, 59(3), 1259–1294.", doi="10.1111/j.1540-6261.2004.00662.x", thesis=4),
    _r("aggarwal2006", "Aggarwal i Wu 2006",
       "Aggarwal, R. K., & Wu, G. (2006). Stock market manipulations. The Journal of Business, 79(4), 1915–1953.",
       doi="10.1086/503652", thesis=1),
    _r("mackinlay1997", "MacKinlay 1997",
       "MacKinlay, A. C. (1997). Event studies in economics and finance. Journal of Economic Literature, 35(1), "
       "13–39.", "peer", thesis=18),
    _r("armitage1995", "Armitage 1995",
       "Armitage, S. (1995). Event study methods and evidence on their performance. Journal of Economic Surveys, "
       "9(1), 25–52.", doi="10.1111/j.1467-6419.1995.tb00109.x"),
    _r("pesaran1992", "Pesaran i Timmermann 1992",
       "Pesaran, M. H., & Timmermann, A. (1992). A simple nonparametric test of predictive performance. Journal of "
       "Business & Economic Statistics, 10(4), 461–465.", doi="10.1080/07350015.1992.10509922"),
    _r("wilson1927", "Wilson 1927",
       "Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. Journal of the "
       "American Statistical Association, 22(158), 209–212.", doi="10.1080/01621459.1927.10502953"),
    _r("spearman1904", "Spearman 1904",
       "Spearman, C. (1904). The proof and measurement of association between two things. The American Journal of "
       "Psychology, 15(1), 72–101.", doi="10.2307/1412159"),
    _r("kunsch1989", "Künsch 1989",
       "Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. The Annals of "
       "Statistics, 17(3), 1217–1241.", doi="10.1214/aos/1176347265"),
    _r("politis1994", "Politis i Romano 1994",
       "Politis, D. N., & Romano, J. P. (1994). The stationary bootstrap. Journal of the American Statistical "
       "Association, 89(428), 1303–1313.", doi="10.1080/01621459.1994.10476870"),
    _r("holm1979", "Holm 1979",
       "Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, "
       "6(2), 65–70.", "peer"),
    _r("harvey2016", "Harvey i in. 2016",
       "Harvey, C. R., Liu, Y., & Zhu, H. (2016). …and the cross-section of expected returns. The Review of Financial "
       "Studies, 29(1), 5–68.", doi="10.1093/rfs/hhv059"),
    _r("bailey2017", "Bailey i in. 2017",
       "Bailey, D. H., Borwein, J. M., López de Prado, M., & Zhu, Q. J. (2017). The probability of backtest "
       "overfitting. The Journal of Computational Finance, 20(4), 39–69.", doi="10.21314/JCF.2016.322"),
    _r("cohen1960", "Cohen 1960",
       "Cohen, J. (1960). A coefficient of agreement for nominal scales. Educational and Psychological Measurement, "
       "20(1), 37–46.", doi="10.1177/001316446002000104"),
    _r("wooldridge1995", "Wooldridge i Jennings 1995",
       "Wooldridge, M., & Jennings, N. R. (1995). Intelligent agents: Theory and practice. The Knowledge Engineering "
       "Review, 10(2), 115–152.", doi="10.1017/S0269888900008122", thesis=30),
]

REFS = {r.id: r for r in _REFS}


def ref(ref_id):
    return REFS[ref_id]


def refs_payload(ids):
    rows = [{"id": i, "short": REFS[i].short, "citation": REFS[i].full(), "kind": REFS[i].kind,
             "doi": REFS[i].doi, "thesis": REFS[i].thesis, "official": REFS[i].official} for i in ids if i in REFS]
    return sorted(rows, key=lambda r: (not r["official"], r["thesis"] or 0))
